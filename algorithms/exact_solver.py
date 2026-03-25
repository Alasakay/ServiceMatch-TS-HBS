import gurobipy as gp
from gurobipy import GRB
import math
import numpy as np
from collections import defaultdict
import time

class GlobalExactSolver:
    """
    Global exact solver using Gurobi optimizer (V7.0).
    Formulates composite service matching as a MIP model,
    aligned with the Greedy/Heuristic scoring functions.
    """
    
    def __init__(self, problem, time_limit_seconds=600, debug=True):
        self.problem = problem
        self.users = problem.users
        self.providers = problem.providers
        self.time_resolution = problem.time_resolution
        self.day_hours = problem.day_hours
        
        self.time_limit = time_limit_seconds 
        self.debug = debug
        self.EPSILON = 1e-6
        self.MIN_DURATION = 0.1
        self.solver_resolution = 0.05  # Finer resolution for solver (3x)

        
        self.scoring_weights = {
            'quality': 0.20,
            'price': 0.20,
            'rating': 0.20,
            'time': 0.20,
            'travel_cost': 0.20
        }

    def log(self, message):
        if self.debug:
            print(f"[GlobalExactSolver-Gurobi-v7.0] {message}")

    def set_scoring_weights(self, weights):
        self.scoring_weights = weights

    def initialize_provider_status(self):
        self.log("initialize_provider_status() called. Initializing initial capacity usage.")
        self.confirmed_usage = {}
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            self.confirmed_usage[provider_id] = provider.get('current_capacity_usage', {})

    def _get_discrete_time_slots(self, resolution=None):
        if resolution is None: resolution = self.time_resolution
        slots = np.arange(0, self.day_hours + resolution, resolution)
        return [round(t, 2) for t in slots]

    def _precompute_possible_starts(self, possible_assignments, all_time_slots):
        possible_starts = {}
        for (user_id, m_idx, provider_id), data in possible_assignments.items():
            service_type = data['type']
            provider = self.providers[provider_id]
            provider_window = data['t_window']
            user = self.users[user_id]
            
            confirmed = self.confirmed_usage.get(provider_id, {}).get(service_type, {})
            max_cap = provider['service_capacities'].get(service_type, 1)
            overbooking = provider['service_overbooking'].get(service_type, 1.0)
            effective_cap = max_cap * overbooking
            
            for t_start in all_time_slots:
                if (t_start >= provider_window['start_time'] - self.EPSILON and
                    t_start <= provider_window['end_time'] + self.EPSILON and
                    t_start >= user['start_time'] - self.EPSILON and
                    t_start <= user['end_time'] + self.EPSILON):
                    
                    # For m>0, use minimum possible duration (with max synergy reduction)
                    # to align with IRA/Greedy actual_duration calculation
                    if m_idx > 0:
                        min_dur = data['base_duration'] * (1 - provider.get('service_reduction_factors', {}).get(service_type, 0.0))
                    else:
                        min_dur = data['base_duration']
                    # Slot calculation aligned with IRA/Greedy
                    start_slot = int(math.floor(t_start / self.time_resolution + self.EPSILON))
                    end_slot = int(math.ceil((t_start + min_dur) / self.time_resolution - self.EPSILON))
                    
                    capacity_ok = True
                    # Check pre-existing confirmed usage only
                    for slot in range(start_slot, end_slot):
                        slot_time = round(slot * self.time_resolution, 2)
                        used = confirmed.get(slot_time, confirmed.get(slot, 0))
                        if used >= effective_cap:
                            capacity_ok = False
                            break
                    
                    if capacity_ok:
                        possible_starts[(user_id, m_idx, provider_id, t_start)] = True
        
        return possible_starts

    def generate_plans(self, users_to_plan=None, user_ordering=None):
        if users_to_plan is None:
            users_to_plan = list(self.users.keys())
        
        self.log(f"Building Gurobi model for {len(users_to_plan)} users (V7.0)...")
        start_build_time = time.time()
        
        model = gp.Model("Global_Service_Composition_Optimal_v7")
        model.setParam('TimeLimit', self.time_limit)
        model.setParam('OutputFlag', 1 if self.debug else 0)
        
        # --- 1. Initialization ---
        self.initialize_provider_status()
        # Solver-resolution time slots
        all_time_slots = self._get_discrete_time_slots(self.solver_resolution)
        # Problem-resolution time slots
        all_problem_slots = self._get_discrete_time_slots(self.time_resolution)
        
        user_services = {} 
        possible_assignments = {} 
        plannable_users = set(users_to_plan)

        for user_id in users_to_plan:
            user = self.users[user_id]
            user_is_plannable = True
            
            for m_idx, service_type in enumerate(user['service_chain']):
                user_services[(user_id, m_idx)] = {
                    'type': service_type,
                    'chain_idx': m_idx
                }
                
                has_at_least_one_provider = False
                
                for provider_id, provider in self.providers.items():
                    if service_type in provider['service_types']:
                        quality_req = user['quality_requirements'].get(service_type, 0.1)
                        provider_q = provider['service_quality'].get(service_type, 0)
                        
                        if provider_q >= quality_req - self.EPSILON:
                            duration = provider['service_durations'].get(service_type, 1.0)
                            
                            data = {
                                'type': service_type,
                                'price': provider['service_prices'].get(service_type, 1e9),
                                'quality': provider_q,
                                'rating': provider['service_ratings'].get(service_type, 3.0) or 3.0,
                                'base_duration': duration, 
                                'p_location': provider['location'],
                                't_window': provider['service_time_windows'].get(service_type, {'start_time': 0, 'end_time': self.day_hours}),
                                'reduction_factor': provider.get('service_reduction_factors', {}).get(service_type, 0.0),
                                'overbooking': provider['service_overbooking'].get(service_type, 1.0)
                            }
                            possible_assignments[(user_id, m_idx, provider_id)] = data
                            has_at_least_one_provider = True
                
                if not has_at_least_one_provider:
                    user_is_plannable = False
                    self.log(f"Warning: User {user_id} service {m_idx} ({service_type}) has no feasible provider. Skipping.")
                    break
            
            if not user_is_plannable:
                plannable_users.discard(user_id)

        self.log(f"Plannable users: {len(plannable_users)} / {len(users_to_plan)}.")

        possible_starts = self._precompute_possible_starts(possible_assignments, all_time_slots)
        
        self.log(f"Enumeration: {len(possible_assignments)} (i,m,j) assignments; {len(possible_starts)} (i,m,j,t) start points")

        # --- 2. Decision Variables ---
        M = self.day_hours * 100
        
        z = model.addVars(possible_starts.keys(), vtype=GRB.BINARY, name="z")
        x = model.addVars(possible_assignments.keys(), vtype=GRB.BINARY, name="x")
        
        PlanSuccess = model.addVars(plannable_users, vtype=GRB.BINARY, name="PlanSuccess")

        w = {}
        synergy_eff_m = {} 
        
        for (i, m) in user_services.keys():
            if i in plannable_users and m > 0:
                synergy_eff_m[(i, m)] = model.addVar(lb=0, ub=1, vtype=GRB.CONTINUOUS, name=f"synergy_eff_{i}_{m}")

        for (i, m, k_curr) in possible_assignments:
            if i in plannable_users and m > 0:
                prev_m_idx = m - 1
                possible_j_prevs = [j for (ii, mm, j) in possible_assignments if ii == i and mm == prev_m_idx]
                for j_prev in possible_j_prevs:
                    w_key = (i, m, j_prev, k_curr)
                    w[w_key] = model.addVar(vtype=GRB.BINARY, name=f"w_{i}_{m}_{j_prev}_{k_curr}")
        
        self.log(f"Added {len(PlanSuccess)} PlanSuccess variables")

        # Same-provider synergy indicator variables (w_time_same)
        w_time_same = {}
        for (i, m, j, t) in possible_starts:
            # If m>0 and provider j serves both service m-1 and m (same provider)
            if m > 0 and (i, m, j, j) in w:
                 w_time_same[(i, m, j, t)] = model.addVar(vtype=GRB.BINARY, name=f"w_time_same_{i}_{m}_{j}_{t}")


        # --- 3. Utility Sub-expression Variables ---
        U_cost = model.addVars(plannable_users, lb=0, ub=1, vtype=GRB.CONTINUOUS, name="U_cost")
        U_quality = model.addVars(plannable_users, lb=0, ub=1, vtype=GRB.CONTINUOUS, name="U_quality")
        U_time = model.addVars(plannable_users, lb=0, ub=1, vtype=GRB.CONTINUOUS, name="U_time")
        U_rating = model.addVars(plannable_users, lb=0, ub=1, vtype=GRB.CONTINUOUS, name="U_rating")
        U_travel = model.addVars(plannable_users, lb=0, ub=1, vtype=GRB.CONTINUOUS, name="U_travel")

        t_start_m = model.addVars(user_services.keys(), lb=0, vtype=GRB.CONTINUOUS, name="t_start_m")
        t_end_m = model.addVars(user_services.keys(), lb=0, vtype=GRB.CONTINUOUS, name="t_end_m")
        travel_time_m = model.addVars(user_services.keys(), lb=0, vtype=GRB.CONTINUOUS, name="travel_time_m")
        actual_duration_m = model.addVars(user_services.keys(), lb=0, vtype=GRB.CONTINUOUS, name="actual_duration_m")
        
        # UserUtilityExpr upper bound set to 1.5 (since quality ratio capped at 1.5/1.5=1.0, but allowing margin)
        UserUtilityExpr = model.addVars(plannable_users, lb=0, ub=1.5, vtype=GRB.CONTINUOUS, name="UserUtilityExpr")
        FinalUtility = model.addVars(plannable_users, lb=0.0, ub=1.5, vtype=GRB.CONTINUOUS, name="FinalUtility")


        # --- 4. Objective Function (Eq. 7) ---
        obj = gp.quicksum(FinalUtility[i] for i in plannable_users)
        model.setObjective(obj, GRB.MAXIMIZE)

        # --- 5. Constraints ---
        self.log("Adding constraints...")
        
        for (i, m, j) in possible_assignments:
            if i in plannable_users:
                model.addConstr(x[(i, m, j)] == gp.quicksum(
                    z[(i, m, j, t)] 
                    for t in all_time_slots if (i, m, j, t) in possible_starts
                ), name=f"Link_z_x_{i}_{m}_{j}")
            
        for (i, m, j_prev, k_curr), w_var in w.items():
            prev_m_idx = m - 1
            if (i, prev_m_idx, j_prev) in x and (i, m, k_curr) in x:
                x_prev = x[(i, prev_m_idx, j_prev)]
                x_curr = x[(i, m, k_curr)]
                
                model.addConstr(w_var <= x_prev, name=f"Linearize_w_A_{i}_{m}_{j_prev}_{k_curr}")
                model.addConstr(w_var <= x_curr, name=f"Linearize_w_B_{i}_{m}_{j_prev}_{k_curr}")
                model.addConstr(w_var >= x_prev + x_curr - 1, name=f"Linearize_w_C_{i}_{m}_{j_prev}_{k_curr}")
            else:
                model.addConstr(w_var == 0, name=f"Zero_w_{i}_{m}_{j_prev}_{k_curr}")

        # McCormick linearization for w_time_same
        # w_time_same = z[i,m,j,t] AND w[i,m,j,j]
        for (i, m, j, t), var in w_time_same.items():
            z_var = z[(i, m, j, t)]
            w_same_var = w[(i, m, j, j)]
            
            model.addConstr(var <= z_var, name=f"Link_w_time_z_{i}_{m}_{j}_{t}")
            model.addConstr(var <= w_same_var, name=f"Link_w_time_w_{i}_{m}_{j}_{t}")
            model.addConstr(var >= z_var + w_same_var - 1, name=f"Link_w_time_LB_{i}_{m}_{j}_{t}")

        # --- 5a. User-level Constraints (Utility Computation) ---
        for user_id in plannable_users:
            user = self.users[user_id]
            services = [s for (i, m), s in user_services.items() if i == user_id]
            num_services = len(services)
            if num_services == 0:
                continue
            total_plan_travel_time = gp.LinExpr()
            
            # Weighted utility expression
            model.addConstr(UserUtilityExpr[user_id] == (
                self.scoring_weights['price'] * U_cost[user_id] +
                self.scoring_weights['quality'] * U_quality[user_id] +
                self.scoring_weights['time'] * U_time[user_id] +
                self.scoring_weights['rating'] * U_rating[user_id] +
                self.scoring_weights['travel_cost'] * U_travel[user_id]
            ), name=f"UserUtilityExpr_{user_id}")
            
            # FinalUtility = UserUtilityExpr * PlanSuccess (McCormick linearization)
            # When PlanSuccess = 1: FinalUtility = UserUtilityExpr
            # When PlanSuccess = 0: FinalUtility = 0
            model.addConstr(FinalUtility[user_id] <= UserUtilityExpr[user_id], 
                            name=f"McCormick_A_{user_id}")
            model.addConstr(FinalUtility[user_id] <= 1.5 * PlanSuccess[user_id], 
                            name=f"McCormick_B_{user_id}")
            model.addConstr(FinalUtility[user_id] >= UserUtilityExpr[user_id] - 1.5 * (1 - PlanSuccess[user_id]), 
                            name=f"McCormick_C_{user_id}")
            model.addConstr(FinalUtility[user_id] >= 0, 
                            name=f"McCormick_D_{user_id}")

            
            # --- Cost Utility (Eq. 2, 10) ---
            total_cost = gp.quicksum(
                x[(i, m_idx, p_id)] * data['price'] 
                for (i, m_idx, p_id), data in possible_assignments.items() if i == user_id
            )
            model.addConstr(total_cost <= user['budget'] + M * (1 - PlanSuccess[user_id]), name=f"Budget_{user_id}")
            
            # U_cost with McCormick: forced to 0 when PlanSuccess=0
            U_cost_raw = 1.0 - (total_cost / max(user['budget'], self.EPSILON))
            model.addConstr(U_cost[user_id] <= U_cost_raw, name=f"U_cost_upper_{user_id}")
            model.addConstr(U_cost[user_id] <= PlanSuccess[user_id], name=f"U_cost_zero_when_fail_{user_id}")
            model.addConstr(U_cost[user_id] >= U_cost_raw - 1.0 * (1 - PlanSuccess[user_id]), 
                            name=f"U_cost_eq_when_success_{user_id}")
            model.addConstr(U_cost[user_id] >= 0, name=f"U_cost_lb_{user_id}")

            # --- Quality Utility (Eq. 3) - Aligned with Greedy ---
            quality_scores_sum = gp.LinExpr()
            for (i, m_idx, p_id), data in possible_assignments.items():
                if i == user_id:
                    req = max(user['quality_requirements'].get(data['type'], 0.1), 0.1)
                    # Aligned with Greedy: min(1.5, quality/req)
                    quality_ratio = data['quality'] / req
                    # Pre-computed constant (Gurobi cannot handle min() directly)
                    quality_score_value = min(1.5, quality_ratio)
                    quality_scores_sum += x[(i, m_idx, p_id)] * quality_score_value
            
            avg_quality_score = model.addVar(lb=0.0, ub=1.5, vtype=GRB.CONTINUOUS, name=f"avg_quality_{user_id}")
            # When PlanSuccess=0, all x=0, so sum=0, avg=0
            model.addConstr(avg_quality_score * num_services == quality_scores_sum, name=f"Avg_Quality_Calc_{user_id}")
            
            # Normalize to [0, 1]
            model.addConstr(U_quality[user_id] == avg_quality_score / 1.5, name=f"U_Quality_Normalize_{user_id}")
            
            # Force U_quality=0 when PlanSuccess=0
            model.addConstr(U_quality[user_id] <= PlanSuccess[user_id], name=f"U_quality_zero_when_fail_{user_id}")

            # --- U_rating (Eq. 5) - Aligned with Heuristics ---
            total_rating_sum = gp.quicksum(
                x[(i, m_idx, p_id)] * data['rating']
                for (i, m_idx, p_id), data in possible_assignments.items() if i == user_id
            )
            avg_rating = model.addVar(lb=1.0, ub=5.0, vtype=GRB.CONTINUOUS, name=f"avg_rating_{user_id}")
            # When PlanSuccess=0, avg_rating defaults to 1.0 (minimum)
            model.addConstr(avg_rating * num_services == total_rating_sum + 1.0 * num_services * (1 - PlanSuccess[user_id]), 
                            name=f"Avg_Rating_Calc_{user_id}")
            model.addConstr(U_rating[user_id] == (avg_rating - 1.0) / 4.0, name=f"U_Rating_Calc_{user_id}")
            
            # Force U_rating=0 when PlanSuccess=0
            model.addConstr(U_rating[user_id] <= PlanSuccess[user_id], name=f"U_rating_zero_when_fail_{user_id}")

            # Per-service timing constraints
            for s in services:
                m_idx = s['chain_idx']
                service_type = s['type']
                
                model.addConstr(t_start_m[(user_id, m_idx)] == gp.quicksum(
                    z[(user_id, m_idx, p_id, t)] * t 
                    for (ii, mm, p_id, t) in possible_starts if ii == user_id and mm == m_idx
                ), name=f"T_Start_{user_id}_{m_idx}")
                
                base_dur = gp.quicksum(
                    x[(user_id, m_idx, p_id)] * data['base_duration']
                    for (ii, mm, p_id), data in possible_assignments.items() if ii == user_id and mm == m_idx
                )
                
                if m_idx > 0:
                    eff_var = synergy_eff_m[(user_id, m_idx)]
                    
                    for j_prev in [j for ii,mm,j in possible_assignments if ii==user_id and mm==m_idx-1]:
                        for p_curr in [p for ii,mm,p in possible_assignments if ii==user_id and mm==m_idx]:
                            eff = self.problem.calculate_collaborative_efficiency(
                                j_prev, p_curr, user_services[(user_id, m_idx-1)]['type'], service_type
                            )
                            w_key = (user_id, m_idx, j_prev, p_curr)
                            if w_key in w:
                                model.addConstr(eff_var >= eff * w[w_key] - M * (1 - w[w_key]))
                                model.addConstr(eff_var <= eff + M * (1 - w[w_key]))
                    
                    reduced_term = gp.quicksum(
                        x[(user_id, m_idx, p_id)] * data['base_duration'] * data['reduction_factor']
                        for (ii, mm, p_id), data in possible_assignments.items() if ii == user_id and mm == m_idx
                    )
                    
                    model.addConstr(actual_duration_m[(user_id, m_idx)] == base_dur - eff_var * reduced_term)
                else:
                    model.addConstr(actual_duration_m[(user_id, m_idx)] == base_dur)
                
                model.addConstr(actual_duration_m[(user_id, m_idx)] <= M * PlanSuccess[user_id])
                model.addConstr(actual_duration_m[(user_id, m_idx)] >= self.MIN_DURATION * PlanSuccess[user_id] - self.EPSILON)

                model.addConstr(t_end_m[(user_id, m_idx)] == t_start_m[(user_id, m_idx)] + actual_duration_m[(user_id, m_idx)])

                for (i_pa, m_pa, j_pa), data_pa in possible_assignments.items():
                    if i_pa == user_id and m_pa == m_idx:
                        provider_window_end = data_pa['t_window']['end_time']
                        model.addConstr(t_end_m[(user_id, m_idx)] <= provider_window_end + M * (1 - x[(i_pa, m_pa, j_pa)]), 
                                        name=f"Provider_T_End_{user_id}_{m_idx}_{j_pa}")

                if m_idx == 0:
                    travel_to_first = gp.LinExpr()
                    for (i, m, p_id), data in possible_assignments.items():
                        if i == user_id and m == m_idx:
                            travel = self.problem.calculate_travel_time(user['start_location'], data['p_location'])
                            model.addConstr(travel_time_m[(user_id, m_idx)] >= travel - M * (1 - x[(i,m,p_id)]), name=f"Travel_Start_{user_id}_{p_id}")
                            travel_to_first += x[(i,m,p_id)] * travel
                    
                    sum_x_first = gp.quicksum(x[(user_id,0,p_id)] for (ii,mm,p_id) in possible_assignments if ii==user_id and mm==0)
                    model.addConstr(travel_time_m[(user_id, m_idx)] <= travel_to_first + M * (1 - sum_x_first))
                    total_plan_travel_time += travel_time_m[(user_id, m_idx)]
                    
                    model.addConstr(t_start_m[(user_id, m_idx)] >= user['start_time'] + travel_time_m[(user_id, m_idx)] - M * (1 - PlanSuccess[user_id]), name=f"U_T_Start_{user_id}")
                
                else:
                    prev_m_idx = m_idx - 1
                    
                    for p_prev in [p for i,m,p in possible_assignments if i==user_id and m==prev_m_idx]:
                        for p_curr in [p for i,m,p in possible_assignments if i==user_id and m==m_idx]:
                            travel = self.problem.calculate_travel_time(self.providers[p_prev]['location'], self.providers[p_curr]['location'])
                            model.addConstr(travel_time_m[(user_id, m_idx)] >= travel - M * (2 - x[(user_id, prev_m_idx, p_prev)] - x[(user_id, m_idx, p_curr)]))
                    
                    # Sequencing constraint: service m must start after service m-1 ends + travel time
                    model.addConstr(
                        t_start_m[(user_id, m_idx)] >= t_end_m[(user_id, prev_m_idx)] + travel_time_m[(user_id, m_idx)] - M * (1 - PlanSuccess[user_id]),
                        name=f"Seq_{user_id}_{m_idx}"
                    )
                    
                    total_plan_travel_time += travel_time_m[(user_id, m_idx)]

            if services:
                last_m_idx = num_services - 1
                travel_from_last = gp.LinExpr()
                for (i, m, p_id), data in possible_assignments.items():
                    if i == user_id and m == last_m_idx:
                        travel = self.problem.calculate_travel_time(data['p_location'], user['end_location'])
                        travel_from_last += x[(i,m,p_id)] * travel
                
                total_plan_travel_time += travel_from_last
                
                model.addConstr(t_end_m[(user_id, last_m_idx)] + travel_from_last <= user['end_time'] + M * (1 - PlanSuccess[user_id]), name=f"U_T_End_{user_id}")
                
                total_plan_duration = (t_end_m[(user_id, last_m_idx)] + travel_from_last) - \
                                      (t_start_m[(user_id, 0)] - travel_time_m[(user_id, 0)])
                time_window = max(self.EPSILON, user['end_time'] - user['start_time'])
                
                # U_time with McCormick: forced to 0 when PlanSuccess=0
                U_time_raw = 1.0 - (total_plan_duration / time_window)
                model.addConstr(U_time[user_id] <= U_time_raw, name=f"U_time_upper_{user_id}")
                model.addConstr(U_time[user_id] <= PlanSuccess[user_id], name=f"U_time_zero_when_fail_{user_id}")
                model.addConstr(U_time[user_id] >= U_time_raw - 1.0 * (1 - PlanSuccess[user_id]), 
                                name=f"U_time_eq_when_success_{user_id}")
                model.addConstr(U_time[user_id] >= 0, name=f"U_time_lb_{user_id}")

                eta = self.problem.time_cost_coefficient
                phi = 0.15 
                travel_cost_budget = max(self.EPSILON, phi * user['budget'])
                
                # U_travel with McCormick: forced to 0 when PlanSuccess=0
                U_travel_raw = 1.0 - (eta * total_plan_travel_time / travel_cost_budget)
                model.addConstr(U_travel[user_id] <= U_travel_raw, name=f"U_travel_upper_{user_id}")
                model.addConstr(U_travel[user_id] <= PlanSuccess[user_id], name=f"U_travel_zero_when_fail_{user_id}")
                model.addConstr(U_travel[user_id] >= U_travel_raw - 1.0 * (1 - PlanSuccess[user_id]), 
                                name=f"U_travel_eq_when_success_{user_id}")
                model.addConstr(U_travel[user_id] >= 0, name=f"U_travel_lb_{user_id}")

        # --- 5b. Assignment Constraints (Eq. 11) ---
        for (i, m) in user_services:
            if i in plannable_users:
                model.addConstr(gp.quicksum(x[(i, m, j)] for j in [jj for ii,mm,jj in possible_assignments if ii==i and mm==m]) == PlanSuccess[i], 
                                name=f"Assign_{i}_{m}")

        # --- 5c. Capacity Constraints (Eq. 12) - Variable Aggregation ---
        self.log("Adding global capacity constraints (Eq. 12) with variable aggregation...")
        res = self.time_resolution
        
        # (provider_id, service_type, slot_idx) -> LinExpr
        slot_usage_exprs = defaultdict(gp.LinExpr)
        
        # Aggregate all z variables into per-slot usage expressions
        for (i, m, p_id, t_start) in possible_starts:
            if i in plannable_users:
                data = possible_assignments[(i, m, p_id)]
                m_type = data['type']
                
                # Base + Delta duration approach for synergy
                base_duration = data['base_duration']
                rf = data.get('reduction_factor', 0.0)

                if m > 0:
                     # Cross-provider baseline synergy (Eff=0.6)
                     dur_base_syn = base_duration * (1 - rf * 0.6)
                     
                     # Same-provider full synergy (Eff=0.95)
                     dur_full_syn = base_duration * (1 - rf * 0.95)
                else:
                     # First service: no synergy
                     dur_base_syn = base_duration
                     dur_full_syn = base_duration
                
                # Compute slot ranges
                start_slot_idx = int(math.floor(t_start / res + self.EPSILON))
                end_slot_base = int(math.ceil((t_start + dur_base_syn) / res - self.EPSILON))
                end_slot_full = int(math.ceil((t_start + dur_full_syn) / res - self.EPSILON))
                
                for slot_idx in range(start_slot_idx, end_slot_base):
                    term = None
                    
                    if slot_idx < end_slot_full:
                        # Region 1: [t, t + dur_full_syn) -> always occupied
                        term = z[(i, m, p_id, t_start)]
                    else:
                        # Region 2: [t + dur_full_syn, t + dur_base_syn) -> conditional on synergy
                        # Not occupied if same-provider full synergy applies
                        term = z[(i, m, p_id, t_start)]
                        if (i, m, p_id, t_start) in w_time_same:
                             term -= w_time_same[(i, m, p_id, t_start)]
                             
                    if term is not None:
                        slot_usage_exprs[(p_id, m_type, slot_idx)] += term
        
        # Add capacity constraints
        constraint_count = 0
        for (p_id, m_type, slot_idx), expr in slot_usage_exprs.items():
            provider = self.providers[p_id]
            max_cap = provider['service_capacities'].get(m_type, 1)
            overbooking = provider['service_overbooking'].get(m_type, 1.0)
            effective_cap = max_cap * overbooking
            
            # Look up confirmed usage (handles both float and int keys)
            confirmed_map = self.confirmed_usage.get(p_id, {}).get(m_type, {})
            slot_time = round(slot_idx * res, 2)
            used = confirmed_map.get(slot_time, confirmed_map.get(slot_idx, 0))
            
            model.addConstr(expr <= effective_cap - used, name=f"Cap_{p_id}_{m_type}_{slot_idx}")
            constraint_count += 1
            
        self.log(f"Added {constraint_count} capacity constraints.")

        # --- 6. Solve ---
        self.log(f"Model built (build time: {time.time() - start_build_time:.2f}s). Solving (time limit: {self.time_limit}s)...")
        
        try:
            model.optimize()
        except gp.GurobiError as e:
            self.log(f"!!! Gurobi error: {e}")
            if e.errno == 10009:
                 self.log("Note: Gurobi license issue. Please check your Gurobi license.")
            return {}

        
        solve_status = model.Status
        sol_count = model.SolCount
        obj_val_str = 'N/A'
        
        if sol_count > 0:
            try:
                obj_val_str = f"{model.ObjVal:.4f}"
            except Exception:
                obj_val_str = "Error getting ObjVal"
        
        self.log(f"Solve complete. Status: {solve_status}, Solutions: {sol_count}, Objective: {obj_val_str}")
        
        # --- 7. Extract Solution ---
        plans = {}
        if solve_status in [GRB.OPTIMAL, GRB.TIME_LIMIT] and sol_count > 0:
            for user_id in plannable_users:
                
                if PlanSuccess[user_id].X < 0.5:
                    self.log(f"User {user_id} not planned by Gurobi (PlanSuccess=0).")
                    continue
                
                plan = []
                user = self.users[user_id]
                services = [s for (i, m), s in user_services.items() if i == user_id]
                
                plan_valid = True
                service_details = {}
                
                try:
                    for s in services:
                        m_idx = s['chain_idx']
                        service_details[m_idx] = {
                            'start_time': t_start_m[(user_id, m_idx)].X,
                            'end_time': t_end_m[(user_id, m_idx)].X,
                            'actual_duration': actual_duration_m[(user_id, m_idx)].X
                        }
                except Exception as e:
                    self.log(f"Warning: User {user_id} (PlanSuccess=1) failed to extract solution: {e}.")
                    plan_valid = False 

                if not plan_valid:
                    continue

                for s in services:
                    m_idx = s['chain_idx']
                    service_added = False
                    for (i, m, j, t) in possible_starts:
                        if (i, m, j, t) in z and z[(i, m, j, t)].X > 0.9:
                            if i == user_id and m == m_idx:
                                service_data = possible_assignments[(i,m,j)]
                                details = service_details[m_idx]
                                
                                plan.append({
                                    'service_type': s['type'],
                                    'provider_id': j,
                                    'start_time': details['start_time'], 
                                    'end_time': details['end_time'],     
                                    'price': service_data['price'],
                                    'quality': service_data['quality'],
                                    'rating': service_data['rating'],
                                    'location': service_data['p_location']
                                })
                                service_added = True
                                break
                    if not service_added and services: 
                        plan_valid = False 
                
                if plan_valid and services:
                    plan.sort(key=lambda x: user['service_chain'].index(x['service_type']))
                    plans[user_id] = plan
                elif not services: 
                    plans[user_id] = []
                elif not plan_valid:
                    self.log(f"User {user_id} plan extraction failed.")
            
            self.log(f"Successfully extracted {len(plans)} / {len(plannable_users)} plans.")
            return plans
        else:
            self.log("No feasible solution found.")
            return {}
