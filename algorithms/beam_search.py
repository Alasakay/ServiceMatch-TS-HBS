import random
import math
import copy
import time
import numpy as np
from collections import defaultdict, deque

class HybridBeamSearchServicePlanGenerator:
    """Hybrid Beam Search Algorithm for Service Plan Generation"""
    
    def __init__(self, problem, debug=True, beam_width=4, max_depth=10, num_orderings=1):
        self.problem = problem
        self.debug = debug
        self.EPSILON = 1e-6
        self.time_resolution = problem.time_resolution
        self.beam_width = beam_width  # Number of candidates to keep at each step
        self.max_depth = max_depth    # Maximum search depth
        self.num_orderings = num_orderings # Number of ordering strategies to try (HBS)
        
        # Scoring weights
        self.scoring_weights = {
            'quality': 0.20,
            'price': 0.20,
            'rating': 0.20,
            'time': 0.20,
            'travel_cost':0.20,
            'loyalty': 0.00,  # Loyalty is not used in this version
            'chance': 0.00  # Chance is not used in this version
        }
        
        # Capacity tracking
        self.provider_status = {}
        self.reserved_capacity = {}
        self.initialize_provider_status()
        
        # Precompute service scarcity
        self.service_scarcity = self._precompute_service_scarcity()
        
        # Cache travel times and service durations
        self.travel_time_cache = {}
        self.service_duration_cache = {}
        self.shadow_prices = {}

    def _time_to_slot(self, time_val):
        """Convert time value to slot index (floor)."""
        return int(math.floor(time_val / self.time_resolution + self.EPSILON))

    def _val_to_slot_floor(self, value):
        """Convert time value to slot index (floor, with epsilon tolerance)."""
        return int(math.floor(value / self.time_resolution + self.EPSILON))

    def _val_to_slot_ceil(self, value):
        """Convert time value to slot index (ceil, with epsilon tolerance)."""
        return int(math.ceil(value / self.time_resolution - self.EPSILON))

    def log(self, message):
        """Log debug message"""
        if self.debug:
            print(f"[IRA] {message}")
    
    def initialize_provider_status(self):
        """Initialize or reset provider capacity status"""
        self.provider_status = {}
        self.reserved_capacity = {}
        
        # Initialize capacity tracking for all providers
        for provider_id, provider in self.problem.providers.items():
            self.provider_status[provider_id] = {}
            self.reserved_capacity[provider_id] = {}
            
            for service_type in provider['service_types']:
                # Load confirmed usage from problem data
                existing_usage = provider.get('current_capacity_usage', {}).get(service_type, {})
                confirmed_usage = defaultdict(int, existing_usage)
                
                time_window = provider['service_time_windows'].get(service_type, {})

                self.provider_status[provider_id][service_type] = {
                    'time_window': time_window,
                    'max_capacity': provider['service_capacities'].get(service_type, 1),
                    'overbooking_factor': provider['service_overbooking'].get(service_type, 1.0),
                    'confirmed_usage': confirmed_usage,
                    'unavailable_intervals': []
                }
                # Initialize reserved capacity as defaultdict
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
        
        # Initial calculation of unavailable intervals
        self.unavailable_intervals = {}
        self.update_unavailable_intervals()

    def update_unavailable_intervals(self):
        """Pre-calculate unavailable intervals for all providers/services"""
        self.unavailable_intervals = {}
        for provider_id in self.problem.providers:
            self.unavailable_intervals[provider_id] = {}
            for service_type in self.problem.providers[provider_id]['service_types']:
                intervals = self._calculate_unavailable_intervals(provider_id, service_type)
                self.unavailable_intervals[provider_id][service_type] = intervals
                # Also update provider_status for _find_possible_start_times
                if provider_id in self.provider_status and service_type in self.provider_status[provider_id]:
                    self.provider_status[provider_id][service_type]['unavailable_intervals'] = intervals

    def _calculate_unavailable_intervals(self, provider_id, service_type):
        """Calculate time intervals where a provider is fully booked"""
        provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
        max_capacity = provider_info.get('max_capacity', 1)
        overbooking = provider_info.get('overbooking_factor', 1.0)
        effective_capacity = max_capacity * overbooking
        
        # Combine confirmed usage and reserved capacity
        total_usage_slots = defaultdict(int)
        
        # Reserved usage (dynamic during planning)
        reserved_usage = self.reserved_capacity.get(provider_id, {}).get(service_type, {})
        for slot, count in reserved_usage.items():
            total_usage_slots[slot] += count
            
        # Confirmed usage from provider_status
        confirmed_usage = provider_info.get('confirmed_usage', {})
        for key, count in confirmed_usage.items():
            try:
                if isinstance(key, (int, float)) or (isinstance(key, str) and key.replace('.','',1).isdigit()):
                     slot = self._time_to_slot(float(key))
                     total_usage_slots[slot] += count
            except:
                pass
        
        # 1. Find overloaded slots
        overloaded_slots = []
        relevant_slots = sorted(total_usage_slots.keys())
                            
        for slot in relevant_slots:
            if total_usage_slots[slot] >= effective_capacity - self.EPSILON:
                overloaded_slots.append(slot)
                
        if not overloaded_slots:
            return []
            
        # 2. Merge consecutive slots into ranges
        unavailable_ranges = []
        
        range_start = overloaded_slots[0]
        range_end = overloaded_slots[0]
        
        for i in range(1, len(overloaded_slots)):
            slot = overloaded_slots[i]
            
            if slot == range_end + 1:
                range_end = slot
            else:
                unavailable_ranges.append((range_start, range_end + 1))
                range_start = slot
                range_end = slot
        
        unavailable_ranges.append((range_start, range_end + 1))
        
        return unavailable_ranges

    def _precompute_service_scarcity(self):
        """Precompute scarcity of each service type"""
        scarcity = {}
        
        for service_type in self.problem.service_types:
            available_providers = 0
            total_capacity = 0
            provider_items = sorted(self.problem.providers.items())
            for provider_id, provider in provider_items:
                if service_type in provider['service_types']:
                    available_providers += 1
                    time_window = provider['service_time_windows'].get(service_type, {})
                    if time_window:
                        window_duration = time_window.get('end_time', 0) - time_window.get('start_time', 0)
                        max_capacity = provider['service_capacities'].get(service_type, 0)
                        overbooking = provider['service_overbooking'].get(service_type, 1.0)
                        total_capacity += window_duration * max_capacity * overbooking
            
            scarcity[service_type] = float('inf') if available_providers == 0 or total_capacity == 0 else 1.0 / (available_providers * total_capacity)
        
        return scarcity
    
    def get_travel_time(self, from_location, to_location):
        """Get cached travel time between locations"""
        if not from_location or not to_location:
            return 0
            
        cache_key = (tuple(from_location), tuple(to_location))
        if cache_key in self.travel_time_cache:
            return self.travel_time_cache[cache_key]
        
        travel_time = self.problem.calculate_travel_time(from_location, to_location)
        self.travel_time_cache[cache_key] = travel_time
        return travel_time
    
    def get_service_duration(self, provider_id, service_type, prev_provider_id=None, prev_service_type=None):
        """Calculate service duration considering collaboration efficiency"""
        cache_key = (provider_id, service_type, prev_provider_id, prev_service_type)
        if cache_key in self.service_duration_cache:
            return self.service_duration_cache[cache_key]
        
        provider = self.problem.providers[provider_id]
        base_duration = provider['service_durations'].get(service_type, 0)
        
        if not prev_provider_id or not prev_service_type:
            self.service_duration_cache[cache_key] = base_duration
            return base_duration
        
        collaboration_efficiency = self.problem.calculate_collaborative_efficiency(
            prev_provider_id, provider_id, prev_service_type, service_type
        )
        
        reduction_factor = provider.get('service_reduction_factors', {}).get(service_type, 0.0)
        actual_duration = base_duration * (1.0 - collaboration_efficiency * reduction_factor)
        self.service_duration_cache[cache_key] = actual_duration
        return actual_duration
    
    def generate_plans(self, users_to_plan=None, user_ordering=None, sorting_strategy='default'):
        """        
        Generate service plans using Beam Search with optional multi-ordering.
        
        Args:
            users_to_plan: List of user IDs to plan for.
            user_ordering: Explicit ordering. If provided, runs a single pass with this ordering.
            sorting_strategy: Strategy for user ordering (used when num_orderings=1).
        """
        if users_to_plan is None:
            users_to_plan = list(self.problem.users.keys())
        
        # 1. If explicit ordering is provided, use it directly
        if user_ordering is not None:
            return self._run_single_pass(users_to_plan, user_ordering)
            
        # 2. If num_orderings <= 1, single pass with specified strategy
        if self.num_orderings <= 1:
            ordering = self._prioritize_users(users_to_plan, strategy=sorting_strategy)
            return self._run_single_pass(users_to_plan, ordering)
            
        # 3. Multi-Ordering search (HBS mode)
        best_plans = {}
        best_total_utility = float('-inf')
        
        # Strategies to try: Default, SJF, and Random fills
        strategies_to_try = []
        strategies_to_try.append('default')
        strategies_to_try.append('sjf')
        
        # Fill remaining slots with random orderings
        remaining_slots = self.num_orderings - len(strategies_to_try)
        for _ in range(remaining_slots):
            strategies_to_try.append('random')
        
        # Evaluate each strategy
        for i, strategy_name in enumerate(strategies_to_try):
            if self.debug:
                 print(f"[HBS] Round {i+1}/{self.num_orderings}: Strategy='{strategy_name}'")
                 
            current_ordering = self._prioritize_users(users_to_plan, strategy=strategy_name)
            current_plans = self._run_single_pass(users_to_plan, current_ordering)
            
            # Score = Acceptance count + plan quality
            current_utility = self._calculate_total_utility(current_plans)
            
            if self.debug:
                print(f"      Result: Acceptance={len(current_plans)}/{len(users_to_plan)}, UtilityScore={current_utility:.2f}")
            
            # Keep best
            if current_utility > best_total_utility:
                best_total_utility = current_utility
                best_plans = current_plans
                if self.debug:
                    print(f"      -> New Best Plan Set Found!")
        
        # Restore capacity state for the best solution
        self.initialize_provider_status()
        for uid, plan in best_plans.items():
            self._reserve_capacity(uid, plan)
            
        return best_plans

    def _run_single_pass(self, users_to_plan, ordered_users):
        """Run a single planning pass with given user ordering."""
        self.initialize_provider_status()
        
        # Ensure all users in users_to_plan are covered
        target_users = [uid for uid in ordered_users if uid in users_to_plan]
        missing = [uid for uid in users_to_plan if uid not in target_users]
        if missing:
             target_users.extend(missing)
             
        plans = {}
        for user_id in target_users:
            plan = self._generate_plan_for_user(user_id)
            if plan and self._validate_plan(user_id, plan):
                plans[user_id] = plan
                self._reserve_capacity(user_id, plan)
        
        return plans

    def _calculate_total_utility(self, plans):
        """Calculate total utility score for a set of plans."""
        if not plans: return 0
        total_score = 0
        for uid, plan in plans.items():
            # Weighted: 10 points per accepted user + 1 per service
            total_score += 10.0 
            total_score += len(plan)
        return total_score

    def _prioritize_users(self, users_to_plan, strategy='default'):
        """
        Prioritize users based on different strategies.
        Strategy:
          'sjf': Shortest Job First (Good for Acceptance)
          'random': Random shuffle (Baseline)
          'heavy': Longest/Hardest First (Good for Utility of heavy users)
          'budget': Highest Budget First
          'default': Original Order (ID order, mimics Greedy)
          'est': Earliest Start Time First (Temporal packing)
        """
        priorities = []
        
        if strategy == 'random':
             shuffled = list(users_to_plan)
             random.shuffle(shuffled)
             return shuffled
        
        if strategy == 'default':
            return list(users_to_plan)
             
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user['service_chain']
            
            priority_score = 0
            
            if strategy == 'sjf':
                # SJF: prioritize by inverse of total scarcity
                total_duration = sum(self.service_scarcity.get(s, 1.0) for s in service_chain)
                priority_score = 1000.0 / max(0.1, total_duration)
                
            elif strategy == 'heavy':
                # Heavy: prioritize by total scarcity (hardest first)
                total_duration = sum(self.service_scarcity.get(s, 1.0) for s in service_chain)
                priority_score = total_duration
                
            elif strategy == 'budget':
                # Budget: highest budget first
                priority_score = user.get('budget', 0)
                
            elif strategy == 'est':
                # Earliest start time first (ascending -> use negative score)
                priority_score = -user.get('start_time', 0)
            
            priorities.append((user_id, priority_score))
        
        priorities.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in priorities]
    
    def _generate_plan_for_user(self, user_id):
        """Generate a plan for a single user using beam search"""
        user = self.problem.users[user_id]
        service_chain = user['service_chain']
        
        # Use beam search to generate the plan
        plan = self._beam_search(user_id, service_chain)
        return plan
    

    def _beam_search(self, user_id, service_chain):
        """
        Beam Search with capacity-aware scheduling.
        
        Key design choices:
        1. Uses _calculate_user_plan_value for global scoring at final selection
        2. Provider diversity constraint: at most 1 candidate per provider in beam
        """
        user = self.problem.users[user_id]
        # Beam state: (partial_plan, current_time, current_location, total_cost, cumulative_score)
        initial_beam = [([], user.get('start_time', 0), user.get('start_location'), 0.0, 0.0)]
        
        current_beam_width = self.beam_width

        for service_idx, service_type in enumerate(service_chain):
            candidates = []
            
            # --- 1. Expansion ---
            for partial_plan, current_time, current_location, current_cost, current_score in initial_beam:
                
                prev_provider_id = partial_plan[-1]['provider_id'] if partial_plan else None
                prev_service_type = partial_plan[-1]['service_type'] if partial_plan else None
                
                remaining_budget = user.get('budget', float('inf')) - current_cost
                
                options = self._find_service_options(
                    user_id, service_type, current_time, current_location, remaining_budget,
                    prev_provider_id, prev_service_type
                )
                
                for option in options:
                    new_plan = partial_plan + [option]
                    new_cost = current_cost + option['price']
                    
                    # Calculate step score for beam ranking
                    step_score = self._calculate_step_score(
                        option, user_id, remaining_budget, current_time, partial_plan
                    )
                    new_cumulative_score = current_score + step_score
                    
                    candidates.append({
                        'plan': new_plan,
                        'time': option['end_time'],
                        'loc': option['location'],
                        'cost': new_cost,
                        'score': new_cumulative_score,
                        'provider_id': option['provider_id'] 
                    })

            if not candidates:
                return None

            # --- 2. Pruning & Selection ---
            candidates.sort(key=lambda x: x['score'] + random.uniform(0, 1e-6), reverse=True)
            
            # Provider diversity: at most max_per_provider candidates per provider
            selected_candidates = []
            max_per_provider = 1 
            
            seen_providers = defaultdict(int)
            for cand in candidates:
                if len(selected_candidates) >= current_beam_width:
                    break
                pid = cand['provider_id']
                if seen_providers[pid] < max_per_provider:
                    selected_candidates.append(cand)
                    seen_providers[pid] += 1
            
            # Fill remaining beam slots if diversity constraint was too strict
            if len(selected_candidates) < current_beam_width:
                remaining_slots = current_beam_width - len(selected_candidates)
                for cand in candidates:
                    if remaining_slots <= 0: break
                    if cand not in selected_candidates:
                        selected_candidates.append(cand)
                        remaining_slots -= 1
            
            # Update beam
            initial_beam = deque([
                (c['plan'], c['time'], c['loc'], c['cost'], c['score']) 
                for c in selected_candidates
            ])

        if not initial_beam:
            return None
            
        # --- 3. Final Selection ---
        # Re-evaluate complete plans using global plan value
        best_plan = None
        best_final_score = float('-inf')
        
        for partial_plan, _, _, _, accumulated_score in initial_beam:
            if self._validate_plan(user_id, partial_plan):
                final_score = self._calculate_user_plan_value(user_id, partial_plan, is_final_evaluation=True)
                if final_score > best_final_score:
                    best_final_score = final_score
                    best_plan = partial_plan
                    
        return best_plan

    def _calculate_step_score(self, option, user_id, remaining_budget, current_time, plan_so_far):
        """
        Calculate per-step score for beam search ranking.
        Aligned with Greedy _calculate_option_score for consistency.
        """
        user = self.problem.users[user_id]
        weights = self.scoring_weights

        # 1. Price Score
        price_score = 1.0 - min(1.0, option['price'] / max(1, remaining_budget))

        # 2. Quality Score (capped at 1.5, normalized to [0, 1])
        quality_req = user.get('quality_requirements', {}).get(option['service_type'], 0)
        quality_ratio = option['quality'] / max(quality_req, 0.1)
        quality_score = min(1.5, quality_ratio) / 1.5

        # 3. Reputation Score
        rating_score = ((option.get('rating') or 3.0) - 1.0) / 4.0

        # 4. Time Score
        user_end_time = user.get('end_time', 24)
        remaining_time_window = max(self.EPSILON, user_end_time - current_time)
        
        wait_time = max(0, option['start_time'] - (current_time + option['travel_time_from_prev']))
        service_duration = option['end_time'] - option['start_time']
        marginal_time_cost = option['travel_time_from_prev'] + wait_time + service_duration
        time_score = 1.0 - min(1.0, marginal_time_cost / remaining_time_window)

        # 5. Travel Cost Score (cumulative approach)
        # A: Cumulative travel time so far
        cumulative_travel_time_so_far = sum(s.get('travel_time_from_prev', 0) for s in plan_so_far)
        
        # B: Updated cumulative travel time
        new_cumulative_travel_time = cumulative_travel_time_so_far + option['travel_time_from_prev']

        # C: Convert to cost
        new_cumulative_travel_cost = self.problem.time_cost_coefficient * new_cumulative_travel_time
        
        # D: Travel cost budget (15% of total budget)
        total_budget = user.get('budget', 1)
        total_travel_budget = total_budget * 0.15 
        
        # E: Travel cost score
        travel_cost_score = 1.0 - min(1.0, new_cumulative_travel_cost / max(1, total_travel_budget))

        # Weighted sum of all dimensions
        base_score = (
            weights.get('price', 0.20) * price_score +
            weights.get('quality', 0.20) * quality_score +
            weights.get('rating', 0.20) * rating_score +
            weights.get('time', 0.20) * time_score +
            weights.get('travel_cost', 0.20) * travel_cost_score
        )

        return max(0, base_score)

    def _calculate_user_plan_value(self, user_id, plan, is_final_evaluation=True):
        """
        Calculate plan utility aligned with Exact Solver (Gurobi) formulation.
        All sub-utilities normalized to [0, 1].
        """
        if not plan: return 0.0

        user = self.problem.users[user_id]
        weights = self.scoring_weights 

        # --- 1. Price Utility ---
        # Gurobi: 1.0 - (total_cost / budget)
        total_service_price = sum(s['price'] for s in plan)
        budget = user.get('budget', total_service_price)
        # Budget exceeded -> infeasible
        if total_service_price > budget + self.EPSILON: return 0.0
        
        price_utility = 1.0 - (total_service_price / max(budget, 1.0))
        price_utility = max(0.0, price_utility)

        # --- 2. Quality Utility ---
        # Gurobi: avg( min(1.5, q/req) ) / 1.5
        quality_scores = []
        for s in plan:
            req = max(user['quality_requirements'].get(s['service_type'], 0.1), 0.1)
            ratio = s['quality'] / req
            capped_ratio = min(1.5, ratio)
            quality_scores.append(capped_ratio)
            
        avg_quality_ratio = sum(quality_scores) / len(plan) if plan else 0.0
        quality_utility = avg_quality_ratio / 1.5

        # --- 3. Reputation Utility ---
        # Gurobi: (avg_rating - 1.0) / 4.0
        avg_rating = sum(s.get('rating', 3.0) or 3.0 for s in plan) / len(plan)
        rating_utility = (avg_rating - 1.0) / 4.0
        rating_utility = max(0.0, min(1.0, rating_utility))

        # --- 4 & 5. Time and Travel Utilities ---
        start_loc, end_loc = user.get('start_location'), user.get('end_location')
        user_window = user.get('end_time', 24) - user.get('start_time', 0)
        
        total_cost, effective_duration, total_travel_time = self._get_plan_cost_and_duration(plan, user)
        
        # Duration exceeds window -> infeasible
        if effective_duration > user_window + self.EPSILON: return 0.0
        
        # Gurobi: 1.0 - (duration / window)
        time_utility = 1.0 - (effective_duration / max(user_window, 1.0))
        time_utility = max(0.0, time_utility)

        # Gurobi: 1.0 - (travel_cost / (0.15*budget))
        travel_cost_budget = budget * 0.15
        total_travel_cost = self.problem.time_cost_coefficient * total_travel_time
        
        travel_utility = 1.0 - (total_travel_cost / max(travel_cost_budget, 1.0))
        travel_utility = max(0.0, travel_utility)
        
        # --- Weighted Sum ---
        final_utility = (
            weights.get('price', 0.20) * price_utility +
            weights.get('quality', 0.20) * quality_utility +
            weights.get('rating', 0.20) * rating_utility +
            weights.get('time', 0.20) * time_utility +
            weights.get('travel_cost', 0.20) * travel_utility
        )
        
        return max(0.0, final_utility)
    
    def _get_plan_cost_and_duration(self, plan, user_data):
        """Calculate total cost, effective duration, and total travel time for a plan."""
        if not plan: return 0, 0, 0
        total_service_price = sum(s['price'] for s in plan)
        total_travel_time = 0
        start_loc, end_loc = user_data.get('start_location'), user_data.get('end_location')
        current_loc = start_loc
        for service in plan:
            travel_time = self.get_travel_time(current_loc, service['location'])
            total_travel_time += travel_time
            current_loc = service['location']
        total_travel_time += self.get_travel_time(current_loc, end_loc)
        total_travel_cost = self.problem.time_cost_coefficient * total_travel_time
        total_cost = total_service_price + total_travel_cost
        travel_to_first = self.get_travel_time(start_loc, plan[0]['location'])
        travel_from_last = self.get_travel_time(plan[-1]['location'], end_loc)
        effective_duration = (plan[-1]['end_time'] - plan[0]['start_time']) + travel_to_first + travel_from_last
        return total_cost, effective_duration, total_travel_time


    def _find_service_options(self, user_id, service_type, current_time, current_location, remaining_budget, prev_provider_id=None, prev_service_type=None):
        """Find all feasible service options for a given service type."""
        options = []
        user = self.problem.users[user_id]
        quality_req = user['quality_requirements'].get(service_type, 0)
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            if service_type not in provider['service_types']: continue
            if provider['service_quality'].get(service_type, 0) < quality_req: continue
            price = provider['service_prices'].get(service_type, float('inf'))
            if price > remaining_budget: continue
            
            travel_time = self.get_travel_time(current_location, provider['location'])
            earliest_arrival = current_time + travel_time
            
            # Calculate duration with collaborative efficiency
            service_duration = self.get_service_duration(provider_id, service_type, prev_provider_id, prev_service_type)

            latest_end = min(user.get('end_time', 24) - self.get_travel_time(provider['location'], user.get('end_location')), provider['service_time_windows'].get(service_type, {}).get('end_time', 24))
            if earliest_arrival + service_duration > latest_end: continue
            
            possible_starts = self._find_possible_start_times(provider_id, service_type, earliest_arrival, latest_end, service_duration)
            if not possible_starts: continue            

            # Select representative start times for beam diversity
            selected_starts = []
            if possible_starts:
                # 1. Earliest start (greedy choice)
                selected_starts.append(possible_starts[0])
                
                # 2. Next few starts for local variety
                limit = min(len(possible_starts), 3)
                if limit > 1:
                    selected_starts.extend(possible_starts[1:limit])
                
                # 3. Sampled later starts for temporal diversity
                remaining_indices = range(limit, len(possible_starts))
                if remaining_indices:
                    num_samples = 3
                    step = max(1, len(remaining_indices) // (num_samples + 1))
                    for i in range(1, num_samples + 1):
                        idx = limit + i * step
                        if idx < len(possible_starts):
                            selected_starts.append(possible_starts[idx])
            
            for start_t in selected_starts:            
                options.append({
                    'service_type': service_type, 'provider_id': provider_id,
                    'start_time': start_t, 'end_time': start_t + service_duration,
                    'price': price, 'quality': provider['service_quality'].get(service_type, 0),
                    'rating': provider['service_ratings'].get(service_type, 3.0) or 3.0,
                    'location': provider['location'], 'travel_time_from_prev': travel_time
                })
            
        return options


    def _reserve_capacity(self, user_id, plan):
        """Reserve capacity with pre-check to prevent violations."""
        # 1. Pre-check: verify all slots have sufficient capacity
        reservations_to_make = []
        
        # Track local delta during multi-service plans
        local_delta_reserved = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        
        for service in plan:
            provider_id = service['provider_id']
            service_type = service['service_type']
            start_time = service['start_time']
            end_time = service['end_time']
            
            # Ensure data structures exist
            if provider_id not in self.reserved_capacity:
                self.reserved_capacity[provider_id] = {}
            if service_type not in self.reserved_capacity[provider_id]:
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
            
            # Convert to slot range
            start_slot = self._val_to_slot_floor(start_time)
            end_slot = self._val_to_slot_ceil(end_time)
            
            # Get capacity limits
            provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
            max_capacity = provider_info.get('max_capacity', 1)
            overbooking = provider_info.get('overbooking_factor', 1.0)
            effective_capacity = max_capacity * overbooking
            confirmed_usage_map = self.problem.providers[provider_id].get('current_capacity_usage', {}).get(service_type, {})

            for slot in range(start_slot, end_slot):
                # Check total usage: reserved + confirmed + local delta from this plan
                current_reserved = self.reserved_capacity[provider_id][service_type].get(slot, 0)
                current_confirmed = confirmed_usage_map.get(slot, 0)
                local_delta = local_delta_reserved[provider_id][service_type][slot]
                
                if current_reserved + current_confirmed + local_delta + 1 > effective_capacity + self.EPSILON:
                     # Capacity would be violated
                     msg = f"Capacity violated: P{provider_id} S{service_type} Slot{slot}. " \
                           f"Conf={current_confirmed}, Res={current_reserved}, LocDelta={local_delta}, " \
                           f"Cap={effective_capacity}, UsageMap={list(confirmed_usage_map.keys())}"
                     raise ValueError(msg)
                
                # Track for subsequent services in same plan
                local_delta_reserved[provider_id][service_type][slot] += 1
                reservations_to_make.append((provider_id, service_type, slot))

        # 2. Commit: all checks passed, apply reservations
        for pid, stype, slot in reservations_to_make:
            self.reserved_capacity[pid][stype][slot] += 1
                
        self.update_unavailable_intervals()

    def _release_capacity(self, user_id, services):
        """Release reserved capacity for a set of services."""
        for service in services:
            provider_id = service['provider_id']
            service_type = service['service_type']
            start_time = service['start_time']
            end_time = service['end_time']
            
            if (provider_id in self.reserved_capacity and 
                service_type in self.reserved_capacity[provider_id]):
                
                start_slot = self._val_to_slot_floor(start_time)
                end_slot = self._val_to_slot_ceil(end_time)
                
                for slot in range(start_slot, end_slot):
                    if slot in self.reserved_capacity[provider_id][service_type]:
                        self.reserved_capacity[provider_id][service_type][slot] -= 1
                        if self.reserved_capacity[provider_id][service_type][slot] <= 0:
                            del self.reserved_capacity[provider_id][service_type][slot]

        self.update_unavailable_intervals()


    def _find_possible_start_times(self, provider_id, service_type, earliest_arrival, latest_end, service_duration):
        """
        Find feasible start times considering capacity constraints.
        Uses slot-based scanning with jump optimization for unavailable ranges.
        """
        provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
        unavailable_ranges = provider_info.get('unavailable_intervals', [])
        
        # Determine effective earliest start
        time_window = provider_info.get('time_window', {})
        provider_start_time = time_window.get('start_time', 0)
        
        if earliest_arrival is None or latest_end is None:
            return []
        
        effective_earliest_start = max(earliest_arrival, provider_start_time)
        latest_possible_start_time = latest_end - service_duration
        
        if effective_earliest_start > latest_possible_start_time + self.EPSILON:
            return []

        start_search_slot = self._val_to_slot_floor(effective_earliest_start)
        end_search_slot_limit = self._val_to_slot_floor(latest_possible_start_time)

        available_starts = []
        unavailable_ranges.sort(key=lambda x: x[0])

        current_slot = start_search_slot
        has_checked_earliest = False

        # Loop guard to prevent infinite loops
        loop_guard = 0
        max_loops = (end_search_slot_limit - start_search_slot) + 50

        while current_slot <= end_search_slot_limit and loop_guard < max_loops:
            loop_guard += 1
            
            # --- A: Determine candidate start time ---
            if not has_checked_earliest:
                current_try_time = effective_earliest_start
                has_checked_earliest = True
            else:
                current_try_time = current_slot * self.time_resolution
                if current_try_time < effective_earliest_start - self.EPSILON:
                    current_slot += 1
                    continue
            
            if current_try_time > latest_possible_start_time + self.EPSILON:
                break

            # --- B: Compute required slot range ---
            absolute_end_time = current_try_time + service_duration
            needed_start_slot = self._val_to_slot_floor(current_try_time)
            needed_end_slot = self._val_to_slot_ceil(absolute_end_time)
            
            # --- C: Check for conflicts ---
            is_conflict = False
            next_jump_slot = current_slot + 1
            
            for u_start, u_end in unavailable_ranges:
                if u_end <= needed_start_slot:
                    continue
                if u_start >= needed_end_slot:
                    break
                
                if max(needed_start_slot, u_start) < min(needed_end_slot, u_end):
                    is_conflict = True
                    # Jump past the unavailable range
                    if u_end > next_jump_slot:
                        next_jump_slot = u_end
                    break
            
            if not is_conflict:
                available_starts.append(current_try_time)
                current_slot += 1
            else:
                # Skip to end of unavailable range
                current_slot = next_jump_slot
                has_checked_earliest = True 
                
        return available_starts
    
    def _validate_plan(self, user_id, plan):
        """Validate a service plan for feasibility."""
        if not plan:
            return False

        user = self.problem.users[user_id]
        quality_requirements = user.get('quality_requirements', {})
        user_overall_start_time = user.get('start_time', 0)
        user_overall_end_time = user.get('end_time', float('inf'))
        user_start_location = user.get('start_location')
        user_end_location = user.get('end_location')

        # 1. Budget check
        total_service_price = sum(service['price'] for service in plan)
        if total_service_price > user.get('budget', float('inf')) + self.EPSILON:
            self.log(f"User {user_id} Validation Fail: Budget exceeded. Total Cost {total_service_price} > Budget {user.get('budget', float('inf'))}")
            return False

        # 2. First service start time feasibility
        if user_start_location and plan[0].get('location'):
            travel_to_first_service = self.get_travel_time(user_start_location, plan[0]['location'])
            effective_first_service_start_time = user_overall_start_time + travel_to_first_service
            if plan[0]['start_time'] < effective_first_service_start_time - self.EPSILON:
                self.log(f"User {user_id} Validation Fail: First service starts too early. PlanStart {plan[0]['start_time']} < EffectiveUserStart {effective_first_service_start_time}")
                return False
        elif plan[0]['start_time'] < user_overall_start_time - self.EPSILON:
            self.log(f"User {user_id} Validation Fail: First service starts before user window. PlanStart {plan[0]['start_time']} < UserOverallStart {user_overall_start_time}")
            return False


        # 3. Per-service checks: quality and sequential timing
        for i in range(len(plan)):
            service = plan[i]
            service_type = service['service_type']

            # 3a. Quality requirement
            required_quality = quality_requirements.get(service_type, 0)
            if service.get('quality', 0) < required_quality - self.EPSILON:
                self.log(f"User {user_id} Validation Fail: Service {service_type} (idx {i}) quality too low. Actual {service.get('quality', 0)} < Required {required_quality}")
                return False

            # 3b. Sequential timing with travel time
            if i > 0:
                prev_service = plan[i-1]
                travel_time = self.get_travel_time(prev_service['location'], service['location'])
                if prev_service['end_time'] + travel_time > service['start_time'] + self.EPSILON:
                    self.log(f"User {user_id} Validation Fail: Time gap issue between service idx {i-1} and {i}. PrevEnd_TT {prev_service['end_time'] + travel_time} > NextStart {service['start_time']}")
                    return False
            
        # 4. Last service end time feasibility
        if user_end_location and plan[-1].get('location'):
            travel_from_last_service = self.get_travel_time(plan[-1]['location'], user_end_location)
            effective_last_service_end_time = plan[-1]['end_time'] + travel_from_last_service
            if effective_last_service_end_time > user_overall_end_time + self.EPSILON:
                self.log(f"User {user_id} Validation Fail: Last service ends too late. PlanEnd_TT {effective_last_service_end_time} > UserOverallEnd {user_overall_end_time}")
                return False
        elif plan[-1]['end_time'] > user_overall_end_time + self.EPSILON:
            self.log(f"User {user_id} Validation Fail: Last service ends after user window. PlanEnd {plan[-1]['end_time']} > UserOverallEnd {user_overall_end_time}")
            return False
        
        # 5. Capacity check: verify slots are not overloaded
        plan_temp_usage = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        
        for service in plan:
            provider_id = service['provider_id']
            service_type = service['service_type']
            start_time = service['start_time']
            end_time = service['end_time']
            
            # Get capacity limits
            provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
            max_capacity = provider_info.get('max_capacity', 1)
            overbooking = provider_info.get('overbooking_factor', 1.0)
            effective_capacity = max_capacity * overbooking
            
            # Current usage
            reserved_usage = self.reserved_capacity.get(provider_id, {}).get(service_type, {})
            confirmed_usage = provider_info.get('confirmed_usage', {})
            
            # Compute slot range
            needed_start_slot = self._val_to_slot_floor(start_time)
            needed_end_slot = self._val_to_slot_ceil(end_time)
            
            # Check each slot
            for slot in range(needed_start_slot, needed_end_slot):
                # Total: reserved + local plan delta + confirmed (+1 for this service)
                current_usage = reserved_usage.get(slot, 0)
                current_usage += plan_temp_usage[provider_id][service_type][slot]
                
                # Add confirmed usage
                for t_val, usage in confirmed_usage.items():
                    try:
                        confirmed_slot = self._time_to_slot(float(t_val))
                        if confirmed_slot == slot:
                            current_usage += usage
                    except ValueError:
                        continue
                
                # Check if adding this service would exceed capacity
                if current_usage + 1 > effective_capacity:
                    return False
                
                # Track local plan usage
                plan_temp_usage[provider_id][service_type][slot] += 1
            
        return True
    

    def reset_all_reservations(self):
        """Reset all reservations to initial state."""
        for provider_id in self.reserved_capacity:
            for service_type in self.reserved_capacity[provider_id]:
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
        
        # Update unavailable intervals
        self.update_unavailable_intervals()