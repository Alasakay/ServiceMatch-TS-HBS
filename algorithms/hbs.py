"""
HBS (Hybrid Beam Search) Algorithm - Enhanced Version
Combines multi-strategy search, beam search, and iterative optimization.
"""

import random
import copy
import math
import numpy as np
from collections import defaultdict
from beam_search import HybridBeamSearchServicePlanGenerator
from greedy import GlobalGreedyServicePlanGenerator
# UserPreferenceModel import removed (not used in algorithm) #

class EnhancedHBS(HybridBeamSearchServicePlanGenerator):
    """Enhanced HBS algorithm with multi-phase optimization."""
    
    def __init__(self, problem, debug=True, beam_width=4, max_depth=10, 
                 num_orderings=4, max_iterations=3, ordering_strategy='enhanced_capacity_aware', 
                 initial_temp=100.0, cooling_rate=0.95, 
                 scoring_weights=None, scoring_strategy='improved', 
                 service_scarcity=None):
        super().__init__(problem, debug, beam_width, max_depth)


        
        self.num_orderings = num_orderings
        self.ordering_strategy = ordering_strategy
        self.max_iterations=max_iterations
        # self.initial_temp = initial_temp
        # self.cooling_rate = cooling_rate
        # self.max_iterations = max_iterations
        
        # Use custom scoring weights if provided
        if scoring_weights is not None:
            self.scoring_weights = scoring_weights
        
        # Validation statistics
        self.validation_stats = {
            'total_swap_attempts': 0,
            'successful_swaps': 0,
            'failed_swaps_basic': 0,
            'failed_swaps_after_reschedule': 0,
            'failed_swaps_final_validation': 0,
            'total_neighbor_attempts': 0,
            'successful_neighbors': 0,
            'swaps_rejected_by_score': 0,
            # --- LNS statistics ---
            'total_lns_attempts': 0,
            'successful_improvements': 0,
            'failed_reconstructions': 0
        }
    
    def _debug_check_violations(self, solution, checkpoint_name):
        """Debug helper: check solution for capacity violations."""
        from collections import defaultdict
        usage = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        res = self.time_resolution
        
        for user_id, plan in solution.items():
            if not plan: continue
            for service in plan:
                pid = service['provider_id']
                stype = service['service_type']
                # Aligned with IRA slot calculation
                EPSILON = 1e-9
                import math
                start_slot = int(math.floor(service['start_time'] / res + EPSILON))
                end_slot = int(math.ceil(service['end_time'] / res - EPSILON))
                for slot in range(start_slot, end_slot):
                    usage[pid][stype][slot] += 1
        
        violations = []
        for pid, stypes in usage.items():
            provider = self.problem.providers[pid]
            for stype, slots in stypes.items():
                cap = provider['service_capacities'].get(stype, 0) * provider['service_overbooking'].get(stype, 1.0)
                for slot, count in slots.items():
                    if count > cap:
                        violations.append(f"P{pid}/S{stype}/Slot{slot}: {count}>{cap}")
        
        if violations:
            print(f"WARNING [{checkpoint_name}] {len(violations)} violations found: {violations[:5]}")
        else:
            print(f"OK [{checkpoint_name}] No violations found.")
        

    def generate_plans(self, users_to_plan=None):
        """
        HBS main entry: Multi-strategy search + iterative optimization.
        
        Workflow:
        1. Multi-strategy search: 4 strategies with beam search
        2. Iterative intra-plan optimization + cross-user swap
        3. Capacity verification and refill
        """
        if users_to_plan is None:
            users_to_plan = list(self.problem.users.keys())
        
        # =================================================================
        # [Step 1] Multi-Strategy Search
        # Test 4 strategies, each with BW (beam width + diversity)
        # =================================================================
        strategies = ['random', 'heavy', 'default', 'est']
        
        best_solution = {}
        best_score = -float('inf')
        best_strategy = None
        
        self.log(f"HBS Multi-Strategy Search: Testing {len(strategies)} strategies (all BW={self.beam_width})...")
        
        for strategy in strategies:
            # Generate user ordering for this strategy
            current_ordering = self._prioritize_users(users_to_plan, strategy)
            
            # Run single planning pass (capacity-aware)
            current_plans = self._run_single_pass(users_to_plan, current_ordering)
            
            # Evaluate solution quality
            current_score = self._evaluate_improved_global_score(current_plans)
            
            self.log(f"  Strategy {strategy} (W={self.beam_width}): Score={current_score:.2f}, Accepted={len(current_plans)}")
            
            # Keep the best solution
            if current_score > best_score:
                best_score = current_score
                best_solution = current_plans
                best_strategy = strategy
        
        self.log(f"Best Strategy: {best_strategy} (Score={best_score:.2f}, Accepted={len(best_solution)})")
        
        # =================================================================
        # [Step 2] State Synchronization
        # =================================================================
        if best_solution:
            self.log("Restoring capacity state for the best solution...")
            self.reset_all_reservations()
            
            for user_id, plan in best_solution.items():
                if plan:
                    self._reserve_capacity(user_id, plan)
            
            # =================================================================
            # [Step 3] Algorithm 4: Advanced Iterative Optimization
            # Phase 1: Intra-plan service reassignment (scarcity + deep replan)
            # Phase 2: Cross-demander service exchange
            # =================================================================
            
            # 1. Establish baseline
            baseline_solution = copy.deepcopy(best_solution)
            baseline_score = self._evaluate_improved_global_score(baseline_solution)
            self.log(f"Optimization Baseline Score: {baseline_score:.4f}")
            
            # 2. Run optimization phases
            optimized_solution = self._enhanced_iterative_optimization(best_solution)
            optimized_solution = self._cross_user_swap_optimization(optimized_solution)
            
            # 3. Evaluate optimized solution
            optimized_score = self._evaluate_improved_global_score(optimized_solution)
            
            final_solution = optimized_solution
            
            # 4. Rollback if optimization degraded score
            if optimized_score < baseline_score - 1e-6:
                self.log(f"Optimization degraded score ({optimized_score:.4f} < {baseline_score:.4f}). Rolling back to baseline.")
                final_solution = baseline_solution
                self._sync_reserved_capacity_from_solution(final_solution)
            else:
                self.log(f"Optimization accepted (Score: {baseline_score:.4f} -> {optimized_score:.4f}).")
            
            # Safety Net: verify and fix capacity violations
            final_solution = self._verify_and_fix_capacity_violations(final_solution)
            
            final_score = self._evaluate_improved_global_score(final_solution)
            self.log(f"Final Score after Safety Check: {final_score:.4f}")
            
            # If safety check dropped score below baseline, revert
            if final_score < baseline_score - 1e-6:
                 self.log(f"Safety check dropped score below baseline ({final_score:.4f} < {baseline_score:.4f}). Reverting to baseline (safe).")
                 final_solution = baseline_solution
                 self._sync_reserved_capacity_from_solution(final_solution)
                 final_solution = self._verify_and_fix_capacity_violations(final_solution)

            self._log_validation_stats()
            return final_solution if final_solution is not None else {}

    def _ruin_and_recreate(self, solution, users_to_plan, num_iterations=5, ruin_size=2):
        """
        Ruin & Recreate metaheuristic.
        Removes a subset of users (ruin) and re-plans them (recreate)
        to escape local optima and improve global solution.
        """
        self.log(f"Starting Ruin & Recreate (Iterations={num_iterations}, RuinSize={ruin_size})...")
        current_solution = copy.deepcopy(solution)
        best_score = self._evaluate_improved_global_score(current_solution)
        
        improved = False
        
        for i in range(num_iterations):
            # accepted_users = [u for u, p in current_solution.items() if p]
            # if len(accepted_users) <= ruin_size:
            #     break
                
            # --- 1. Ruin  ---
            #
            # random.shuffle(accepted_users)
            # victims = accepted_users[:ruin_size]
            
            # Deep Copy
            # candidate_solution = copy.deepcopy(current_solution)
            
            # # Victims
            # for vid in victims:
            # # ： self.reserved_capacity
            # # HBS ，
            # # _refill_failed_users candidate_solution
            #     del candidate_solution[vid]
            # self._release_capacity(vid, current_solution[vid]) # helper，
            
            # # HBS _release_capacity。
            # # reset_all_reservations + loop reserve 。
            # # ， Ruin & Recreate ，。
            
            # Safe implementation:
            # 1. Backup current solution
            backup_solution = copy.deepcopy(current_solution)
            
            # 2. Select victims
            accepted_users = [u for u, p in current_solution.items() if p]
            if len(accepted_users) <= ruin_size:
                break
            victims = random.sample(accepted_users, ruin_size)
            
            # 3. Destroy (release capacity for victims)
            for vid in victims:
                self._release_capacity_for_plan(current_solution[vid])
                del current_solution[vid]
                
            # 4. Recreate (re-plan via beam search)
            # _refill_failed_users
            # victims 'failed_users' ( solution )
            # 。
            current_solution = self._refill_failed_users(current_solution, users_to_plan)
            
            # 5. Evaluate
            new_score = self._evaluate_improved_global_score(current_solution)
            
            if new_score > best_score + 1e-4:
                self.log(f"  [Ruin&Recreate] Improvement found! Score: {best_score:.4f} -> {new_score:.4f}")
                best_score = new_score
                improved = True
                # Keep current_solution as new best
            else:
                # Revert to backup
                # self.log(f"  [Ruin&Recreate] No improvement ({new_score:.4f} <= {best_score:.4f}). Reverting...")
                current_solution = backup_solution
                # Restore capacity state from backup
                self.reset_all_reservations() 
                users_to_drop = []
                for u, p in current_solution.items():
                    if p: 
                        try:
                            self._reserve_capacity(u, p)
                        except ValueError:
                            self.log(f"Warning: Failed to restore User {u} during Revert. Dropping to maintain validity.")
                            users_to_drop.append(u)
                
                for u in users_to_drop:
                    del current_solution[u]
        
        return current_solution

    def _release_capacity_for_plan(self, plan):
        """Release all reserved capacity for a plan."""
        if not plan: return
        res = self.time_resolution
        import math
        EPSILON = 1e-9
        
        for service in plan:
            pid = service['provider_id']
            stype = service['service_type']
            start_slot = int(math.floor(service['start_time'] / res + EPSILON))
            end_slot = int(math.ceil(service['end_time'] / res - EPSILON))
            
            for slot in range(start_slot, end_slot):
                self.reserved_capacity[pid][stype][slot] -= 1

        else:
            return {}

    def _refill_failed_users(self, solution, users_to_plan):
        """
        Attempt to re-plan failed users using remaining capacity.
        May succeed if other users' removal freed up resources.
        """
        if not users_to_plan: return solution
        
        failed_users = [u for u in users_to_plan if u not in solution or not solution[u]]
        if not failed_users: return solution
        
        # Randomize order to avoid bias
        random.shuffle(failed_users)
        
        refilled_count = 0
        for user_id in failed_users:
            user = self.problem.users[user_id]
            # Use beam search to re-plan (respects current reserved_capacity)
            try:
                plan = self._beam_search(user_id, user['service_chain'])
                
                if plan and self._validate_plan(user_id, plan):
                    solution[user_id] = plan
                    self._reserve_capacity(user_id, plan)
                    refilled_count += 1
            except Exception as e:
                pass
                
        if refilled_count > 0:
            self.log(f"Refill SUCCESS: recovered {refilled_count} users using fragmented capacity.")
            
        return solution
    
    def _verify_and_fix_capacity_violations(self, solution):
        """
        Post-processing safety check: detect and fix capacity violations.
        Rebuilds slot usage from solution plans, removes violating users,
        then attempts to refill them.
        """
        if not solution:
            return solution
        
        # Step 1: Build slot usage map from solution
        # slot_usage[pid][stype][slot] = set of user_ids
        slot_usage = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        
        for user_id, plan in solution.items():
            if not plan:
                continue
            for service in plan:
                pid = service['provider_id']
                stype = service['service_type']
                start_slot = self._val_to_slot_floor(service['start_time'])
                end_slot = self._val_to_slot_ceil(service['end_time'])
                for slot in range(start_slot, end_slot):
                    slot_usage[pid][stype][slot].add(user_id)
        
        # Step 2: Find violations
        violation_user_counts = defaultdict(int)
        
        for pid, services in slot_usage.items():
            provider = self.problem.providers.get(pid, {})
            confirmed_all = provider.get('current_capacity_usage', {})
            for stype, slots in services.items():
                max_cap = provider.get('service_capacities', {}).get(stype, 1)
                overbook = provider.get('service_overbooking', {}).get(stype, 1.0)
                effective_cap = max_cap * overbook
                confirmed_map = confirmed_all.get(stype, {})
                for slot, users_in_slot in slots.items():
                    confirmed = confirmed_map.get(slot, 0)
                    if len(users_in_slot) + confirmed > effective_cap + self.EPSILON:
                        for uid in users_in_slot:
                            violation_user_counts[uid] += 1
        
        if not violation_user_counts:
            # No violations, just sync capacity state
            self._sync_reserved_capacity_from_solution(solution)
            return solution
        
        # Step 3: Iteratively remove worst violators
        self.log(f"Capacity audit: {len(violation_user_counts)} users involved in violations. Fixing...")
        removed_users = []
        
        for _ in range(len(violation_user_counts) + 1):
            if not violation_user_counts:
                break
            worst_user = max(violation_user_counts, key=violation_user_counts.get)
            solution[worst_user] = None
            removed_users.append(worst_user)
            
            #
            slot_usage = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
            for user_id, plan in solution.items():
                if not plan:
                    continue
                for service in plan:
                    pid = service['provider_id']
                    stype = service['service_type']
                    start_slot = self._val_to_slot_floor(service['start_time'])
                    end_slot = self._val_to_slot_ceil(service['end_time'])
                    for slot in range(start_slot, end_slot):
                        slot_usage[pid][stype][slot].add(user_id)
            
            violation_user_counts = defaultdict(int)
            for pid, services in slot_usage.items():
                provider = self.problem.providers.get(pid, {})
                confirmed_all = provider.get('current_capacity_usage', {})
                for stype, slots in services.items():
                    max_cap = provider.get('service_capacities', {}).get(stype, 1)
                    overbook = provider.get('service_overbooking', {}).get(stype, 1.0)
                    effective_cap = max_cap * overbook
                    confirmed_map = confirmed_all.get(stype, {})
                    for slot, users_in_slot in slots.items():
                        confirmed = confirmed_map.get(slot, 0)
                        if len(users_in_slot) + confirmed > effective_cap + self.EPSILON:
                            for uid in users_in_slot:
                                violation_user_counts[uid] += 1
            
            if not violation_user_counts:
                break
        
        if removed_users:
            self.log(f"Removed {len(removed_users)} users to fix violations: {removed_users}")
        
        # Step 4: Sync reserved_capacity with cleaned solution
        self._sync_reserved_capacity_from_solution(solution)
        
        # Step 5: Attempt to refill removed users
        if removed_users:
            self.log(f"Attempting to refill {len(removed_users)} removed users...")
            solution = self._refill_failed_users(solution, removed_users)
            
        return solution
    
    def _sync_reserved_capacity_from_solution(self, solution):
        """Rebuild reserved_capacity from solution plans."""
        self.reset_all_reservations()
        for user_id, plan in solution.items():
            if plan:
                try:
                    self._reserve_capacity(user_id, plan)
                except ValueError:
                    self.log(f"WARNING: Sync reserve failed for user {user_id}, removing plan")
                    solution[user_id] = None


    def _generate_enhanced_user_orderings(self, users_to_plan):
        """
        Generate diverse user orderings to explore different planning sequences.
        """
        orderings = []
        
        # Strategy -1: Default ordering (Greedy baseline)
        orderings.append(list(users_to_plan))
        self.log("Strategy -1 added: Default Input Ordering (Greedy Baseline)")

        # Strategy 0: IRA ordering (The Anchor)
        ira_ordering = self._prioritize_users(users_to_plan)
        orderings.append(ira_ordering)
        self.log("Strategy 0 added: IRA Baseline Ordering (Anchor)")

        # Strategy 1: Enhanced capacity-aware ordering
        orderings.append(self._enhanced_capacity_aware_ordering(users_to_plan))
        
        # Strategy 2: Time-constraint ordering
        orderings.append(self._time_constraint_ordering(users_to_plan))
        
        # Strategy 3: Revenue-optimized ordering
        orderings.append(self._revenue_optimized_ordering(users_to_plan))
        
        # Strategy 4: Random ordering
        if len(orderings) < self.num_orderings:
            random_ordering = list(users_to_plan)
            random.shuffle(random_ordering)
            orderings.append(random_ordering)
        
        return orderings[:self.num_orderings]



    def _enhanced_capacity_aware_ordering(self, users_to_plan):
        """"""
        user_scores = []
        
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user.get('service_chain', [])
            
            # ：
            capacity_score = 0
            for service_type in service_chain:
                available_providers = self._get_available_providers(service_type)
                if available_providers:
                    #
                    high_quality_count = sum(1 for p in available_providers 
                                           if p.get('quality', {}).get(service_type, 0) > 0.7)
                    total_count = len(available_providers)
                    scarcity_bonus = (total_count - high_quality_count) / max(total_count, 1)
                    capacity_score += (1.0 / max(1, total_count)) * (1 + scarcity_bonus)
                else:
                    capacity_score += 10 #
            
            #
            time_window = max(1, user.get('end_time', 24) - user.get('start_time', 0))
            time_urgency = len(service_chain) / time_window
            
            # （/）
            budget_efficiency = user.get('budget', 100) / max(1, len(service_chain))
            
            #
            total_score = (0.5 * capacity_score + 
                          0.3 * time_urgency + 
                          0.2 * (budget_efficiency / 100))
            
            user_scores.append((user_id, total_score))
        
        user_scores.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in user_scores]

    def _revenue_optimized_ordering(self, users_to_plan):
        """"""
        user_scores = []
        
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user.get('service_chain', [])
            budget = user.get('budget', 0)
            
            # ： *
            # estimated_acceptance = self._estimate_user_acceptance_probability(user_id)
            potential_revenue = budget * 0.15 # 15%
            
            #
            chain_multiplier = 1 + 0.1 * len(service_chain)
            
            revenue_score = potential_revenue * chain_multiplier
            user_scores.append((user_id, revenue_score))
        
        user_scores.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in user_scores]

    def _time_constraint_ordering(self, users_to_plan):
        """"""
        user_scores = []
        
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user.get('service_chain', [])
            
            #
            time_window = user.get('end_time', 24) - user.get('start_time', 0)
            min_required_time = len(service_chain) * 1.5 # 1.5
            time_pressure = min_required_time / max(time_window, 0.1)
            
            #
            providers_in_window = 0
            for service_type in service_chain:
                providers_in_window += self._count_providers_in_time_window(
                    service_type, user.get('start_time', 0), user.get('end_time', 24)
                )
            
            availability_score = providers_in_window / max(len(service_chain), 1)
            
            #
            time_score = time_pressure * (2 - availability_score) #
            user_scores.append((user_id, time_score))
        
        user_scores.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in user_scores]

    def _balanced_strategy_ordering(self, users_to_plan):
        """"""
        user_scores = []
        
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user.get('service_chain', [])
            
            #
            complexity_score = len(service_chain) #
            quality_requirements = sum(user.get('quality_requirements', {}).values())
            budget_ratio = user.get('budget', 0) / max(len(service_chain) * 100, 1)
            
            #
            balanced_score = (0.4 * complexity_score + 
                            0.3 * quality_requirements + 
                            0.3 * budget_ratio)
            
            user_scores.append((user_id, balanced_score))
        
        user_scores.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in user_scores]


    # HBS.py EnhancedHBS ， _evaluate_improved_global_score
    def _evaluate_improved_global_score(self, solution):
        """
        “”“”。
        """
        if not solution:
            return 0.0

        num_users = len(solution)
        if num_users == 0:
            return 0.0

        # --- 1：“”  ---
        total_utility = 0
        for user_id, plan in solution.items():
            # 、
            total_utility += self._calculate_user_plan_value(user_id, plan)

        return total_utility

    def _get_provider_average_rating(self, provider):
        """
        。
        """
        #
        service_ratings = provider.get('service_ratings', {})
        
        if not service_ratings:
            # ，
            return 3.0
        
        #
        total_rating = 0
        rating_count = 0
        for rating in service_ratings.values():
            if rating is not None:
                total_rating += rating
                rating_count += 1
        
        return total_rating / rating_count if rating_count > 0 else 3.0

    def _calculate_user_plan_value(self, user_id, plan, is_final_evaluation=False):
        """
        [HBS SOTA ]，。
        """
        # 1. ，super（IRA），
        #
        base_user_utility = super()._calculate_user_plan_value(user_id, plan, is_final_evaluation)
        
        # 0（），
        if base_user_utility <= 0:
            return 0.0

        # 2. “”
        weights = self.scoring_weights # HBS 、 weights
        
        avg_loyalty_score = sum(self._calculate_loyalty_score(self.problem.providers[s['provider_id']]) for s in plan) / len(plan)
        avg_chance_score = sum(self._calculate_chance_score(self.problem.providers[s['provider_id']]) for s in plan) / len(plan)
        
        ecosystem_bonus = (
            weights.get('loyalty', 0.00) * avg_loyalty_score +
            weights.get('chance', 0.00) * avg_chance_score
        )

        # 3.
        final_score = base_user_utility + ecosystem_bonus
        
        return max(0, final_score)

    def _safe_iterative_optimization(self, initial_solution):
        """
        Algorithm 5
        
        ：，
        1. "，"
        2.
        3.
        4.
        """
        self.log("Starting Safe Iterative Optimization...")
        
        #
        initial_users = sum(1 for p in initial_solution.values() if p)
        initial_score = self._evaluate_improved_global_score(initial_solution)
        improvements_count = 0
        
        # ，
        for user_id, plan in list(initial_solution.items()):
            if not plan:
                continue
            
            for service_idx in range(len(plan)):
                service = plan[service_idx]
                original_provider_id = service['provider_id']
                original_service_type = service['service_type']
                
                #
                original_utility = self._calculate_user_plan_value(user_id, plan, is_final_evaluation=True)
                
                #
                candidates = self._find_alternative_providers_for_service(
                    user_id, plan, service_idx, original_provider_id
                )
                
                if not candidates:
                    continue
                
                #
                best_improvement = None
                best_improvement_utility = original_utility
                
                for candidate_provider_id, candidate_timeslots in candidates:
                    # 1. （）
                    if not self._try_reserve_capacity_for_service(
                        user_id, candidate_provider_id, original_service_type, candidate_timeslots
                    ):
                        continue # ，
                    
                    # 2.
                    new_plan = copy.deepcopy(plan)
                    new_service = self._create_service_assignment(
                        user_id, new_plan, service_idx, 
                        candidate_provider_id, candidate_timeslots, original_service_type
                    )
                    if new_service is None:
                        # ，
                        self._release_capacity_for_service(
                            user_id, candidate_provider_id, original_service_type, candidate_timeslots
                        )
                        continue
                    
                    new_plan[service_idx] = new_service
                    
                    #
                    if not self._validate_plan(user_id, new_plan):
                        self._release_capacity_for_service(
                            user_id, candidate_provider_id, original_service_type, candidate_timeslots
                        )
                        continue
                    
                    new_utility = self._calculate_user_plan_value(user_id, new_plan, is_final_evaluation=True)
                    
                    # 3. ：
                    if new_utility > best_improvement_utility + 0.001: #
                        # （）
                        if best_improvement is not None:
                            self._release_capacity_for_service(
                                user_id, best_improvement[0], original_service_type, best_improvement[1]
                            )
                        best_improvement = (candidate_provider_id, candidate_timeslots, new_plan, new_service)
                        best_improvement_utility = new_utility
                    else:
                        # ，
                        self._release_capacity_for_service(
                            user_id, candidate_provider_id, original_service_type, candidate_timeslots
                        )
                
                # 4.
                if best_improvement is not None:
                    candidate_provider_id, candidate_timeslots, new_plan, new_service = best_improvement
                    
                    #
                    self._release_capacity_for_service(
                        user_id, original_provider_id, original_service_type, 
                        self._get_timeslots_for_service(user_id, service)
                    )
                    
                    #
                    initial_solution[user_id] = new_plan
                    plan = new_plan #
                    improvements_count += 1
                    self.log(f"  User {user_id} Service {service_idx}: Improved from provider {original_provider_id} to {candidate_provider_id}")
        
        # ：
        final_users = sum(1 for p in initial_solution.values() if p)
        final_score = self._evaluate_improved_global_score(initial_solution)
        
        self.log(f"Safe Optimization Complete: {improvements_count} improvements made")
        self.log(f"  Users: {initial_users} -> {final_users} (should be equal)")
        self.log(f"  Score: {initial_score:.4f} -> {final_score:.4f}")
        
        if final_users < initial_users:
            self.log("WARNING: User loss detected! This should not happen.")
        
        return initial_solution

    def _find_alternative_providers_for_service(self, user_id, plan, service_idx, exclude_provider_id):
        """
        
        : [(provider_id, timeslots), ...]
        """
        service = plan[service_idx]
        service_type = service['service_type']
        user = self.problem.users[user_id]
        
        candidates = []
        
        for provider_id, provider in self.problem.providers.items():
            if provider_id == exclude_provider_id:
                continue
            
            # （IRA）
            if service_type not in provider.get('service_types', []):
                continue
            
            # （IRA）
            provider_quality = provider.get('service_quality', {}).get(service_type, 0)
            user_quality_req = user.get('service_requirements', {}).get(service_type, {}).get('min_quality', 0)
            if provider_quality < user_quality_req:
                continue
            
            #
            #
            earliest_start = user.get('start_time', 0)
            latest_end = user.get('end_time', 24)
            
            if service_idx > 0:
                prev_service = plan[service_idx - 1]
                prev_end = prev_service.get('end_time', earliest_start)
                # travel time
                prev_provider_data = self.problem.providers[prev_service['provider_id']]
                travel_time = self._calculate_travel_time(
                    prev_provider_data.get('location', (0, 0)),
                    provider.get('location', (0, 0))
                )
                earliest_start = max(earliest_start, prev_end + travel_time)
            
            if service_idx < len(plan) - 1:
                next_service = plan[service_idx + 1]
                next_start = next_service.get('start_time', latest_end)
                next_provider_data = self.problem.providers[next_service['provider_id']]
                travel_time = self._calculate_travel_time(
                    provider.get('location', (0, 0)),
                    next_provider_data.get('location', (0, 0))
                )
                latest_end = min(latest_end, next_start - travel_time)
            
            # （IRA）
            duration = provider.get('service_durations', {}).get(service_type, 1.0)
            
            #
            if earliest_start + duration > latest_end:
                continue
            
            #
            available_slots = self._find_available_timeslots(
                provider_id, service_type, earliest_start, latest_end, duration
            )
            
            if available_slots:
                candidates.append((provider_id, available_slots))
        
        # （、）
        return candidates[:10] #

    def _try_reserve_capacity_for_service(self, user_id, provider_id, service_type, timeslots):
        """，（IRAprovider_status）"""
        try:
            provider = self.problem.providers[provider_id]
            # （IRA _reserve_capacity ）
            provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
            max_capacity = provider_info.get('max_capacity', 1)
            overbooking = provider_info.get('overbooking_factor', 1.0)
            effective_capacity = max_capacity * overbooking
            
            #
            if provider_id not in self.reserved_capacity:
                self.reserved_capacity[provider_id] = {}
            if service_type not in self.reserved_capacity[provider_id]:
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
            
            confirmed_usage_map = provider.get('current_capacity_usage', {}).get(service_type, {})
            
            for slot in timeslots:
                current_reserved = self.reserved_capacity[provider_id][service_type].get(slot, 0)
                current_confirmed = confirmed_usage_map.get(slot, 0)
                
                if current_reserved + current_confirmed + 1 > effective_capacity + self.EPSILON:
                    # ，
                    for prev_slot in timeslots:
                        if prev_slot == slot:
                            break
                        self.reserved_capacity[provider_id][service_type][prev_slot] -= 1
                    return False
                self.reserved_capacity[provider_id][service_type][slot] += 1
            return True
        except Exception:
            return False

    def _release_capacity_for_service(self, user_id, provider_id, service_type, timeslots):
        """（IRAreserved_capacity）"""
        if not timeslots:
            return
        if provider_id not in self.reserved_capacity:
            return
        if service_type not in self.reserved_capacity[provider_id]:
            return
        for slot in timeslots:
            current = self.reserved_capacity[provider_id][service_type].get(slot, 0)
            if current > 0:
                self.reserved_capacity[provider_id][service_type][slot] = current - 1

    def _get_timeslots_for_service(self, user_id, service):
        """"""
        start_time = service.get('start_time', 0)
        end_time = service.get('end_time', 0)
        if end_time <= start_time:
            return []
        
        #
        slot_duration = getattr(self.problem, 'slot_duration', 0.1)
        start_slot = int(start_time / slot_duration)
        end_slot = int(math.ceil(end_time / slot_duration))
        return list(range(start_slot, end_slot))

    def _find_available_timeslots(self, provider_id, service_type, earliest_start, latest_end, duration):
        """（IRA provider_status）"""
        provider = self.problem.providers[provider_id]
        
        # （IRA）
        if service_type not in provider.get('service_types', []):
            return None
        
        # （IRA）
        provider_info = self.provider_status.get(provider_id, {}).get(service_type, {})
        max_capacity = provider_info.get('max_capacity', 1)
        overbooking = provider_info.get('overbooking_factor', 1.0)
        effective_capacity = max_capacity * overbooking
        
        slot_duration = getattr(self.problem, 'slot_duration', 0.1)
        confirmed_usage_map = provider.get('current_capacity_usage', {}).get(service_type, {})
        
        #
        if provider_id not in self.reserved_capacity:
            self.reserved_capacity[provider_id] = {}
        if service_type not in self.reserved_capacity[provider_id]:
            self.reserved_capacity[provider_id][service_type] = defaultdict(int)
        
        #
        start_slot = int(earliest_start / slot_duration)
        end_slot = int(latest_end / slot_duration)
        required_slots = int(math.ceil(duration / slot_duration))
        
        #
        for window_start in range(start_slot, end_slot - required_slots + 1):
            window_ok = True
            for offset in range(required_slots):
                slot = window_start + offset
                current_reserved = self.reserved_capacity[provider_id][service_type].get(slot, 0)
                current_confirmed = confirmed_usage_map.get(slot, 0)
                if current_reserved + current_confirmed >= effective_capacity:
                    window_ok = False
                    break
            
            if window_ok:
                return list(range(window_start, window_start + required_slots))
        
        return None

    def _create_service_assignment(self, user_id, plan, service_idx, provider_id, timeslots, service_type):
        """"""
        try:
            provider = self.problem.providers[provider_id]
            provider_service = provider.get('services', {}).get(service_type, {})
            slot_duration = getattr(self.problem, 'slot_duration', 0.1)
            
            start_time = min(timeslots) * slot_duration if timeslots else 0
            end_time = (max(timeslots) + 1) * slot_duration if timeslots else 0
            
            # travel_time_from_prev
            travel_time_from_prev = 0
            if service_idx > 0:
                prev_service = plan[service_idx - 1]
                prev_provider = self.problem.providers[prev_service['provider_id']]
                travel_time_from_prev = self._calculate_travel_time(
                    prev_provider.get('location', (0, 0)), 
                    provider.get('location', (0, 0))
                )
            
            return {
                'service_type': service_type,
                'provider_id': provider_id,
                'start_time': start_time,
                'end_time': end_time,
                'price': provider_service.get('price', 0),
                'quality': provider_service.get('quality', 0),
                'rating': provider_service.get('rating', 3.0),
                'travel_time_from_prev': travel_time_from_prev
            }
        except:
            return None

    # def _enhanced_iterative_optimization(self, initial_solution):
    #     """
    # “”。
    # “”，“”。
    #     """
    #     self.log("Starting targeted iterative optimization with rescheduling...")
    #     current_solution = copy.deepcopy(initial_solution)
        
    # # 1.
    #     opportunities = self._find_improvement_opportunities(current_solution)
    #     if not opportunities:
    #         self.log("No improvement opportunities found. Returning original solution.")
    #         return current_solution

    #     self.log(f"Found {len(opportunities)} potential improvement points.")
        
    # # ，
    # max_passes =self.max_iterations # ，2
    #     for i in range(max_passes):
    #         improvement_made_in_pass = False
    #         self.log(f"--- Optimization Pass {i+1}/{max_passes} ---")
            
    #         for op_type, user_id, service_idx in opportunities:
    # # 2. “”（）
    #             if self._try_targeted_reassignment_with_reschedule(current_solution, user_id, service_idx):
    #                 improvement_made_in_pass = True
            
    # # ，
    #         if not improvement_made_in_pass:
    #             self.log("No further improvements in this pass. Stopping optimization.")
    #             break
            
    # # ，，
    #         opportunities = self._find_improvement_opportunities(current_solution)

    #     self.log("Targeted optimization finished.")
    #     return current_solution


    # def _find_improvement_opportunities(self, solution):
    #     """
    # [V2 ]，“”。
    #     """
    #     opportunities = []
    #     for user_id, plan in solution.items():
    #         if not plan: continue
            
    #         avg_price = sum(s['price'] for s in plan) / len(plan)
    #         avg_quality = sum(s['quality'] for s in plan) / len(plan)
            
    #         for i, service in enumerate(plan):
    # # 1：
    #             if service['price'] > avg_price * 1.3:
    #                 opportunities.append(('high_cost', user_id, i))
                
    # # 2：
    #             if service['quality'] < avg_quality * 0.9:
    #                 opportunities.append(('low_quality', user_id, i))
                    
    # # 3：
    #             if (service.get('rating', 3.0) or 3.0) < 3.5:
    #                 opportunities.append(('low_rating', user_id, i))

    # # 4：
    # # travel_time_from_prev ，
    # # (：)
    #             avg_travel_time = sum(s.get('travel_time_from_prev', 0) for s in plan) / len(plan)
    #             if service.get('travel_time_from_prev', 0) > avg_travel_time * 1.5 and avg_travel_time > 0.1:
    #                 opportunities.append(('high_travel', user_id, i))

    #     random.shuffle(opportunities)
    #     return opportunities

    def _enhanced_iterative_optimization(self, initial_solution):
        """
        [SOTA V3]
        
        ：
        1. “/”“”。
        2. “”“”。
        """
        self.log("Starting Scarcity-Aware Deep Optimization...")
        current_solution = copy.deepcopy(initial_solution)
        
        # 1. / (Heatmap)
        # provider ，
        provider_usage = defaultdict(int)
        for plan in current_solution.values():
            if not plan: continue
            for s in plan:
                provider_usage[s['provider_id']] += 1
        
        # Providers (Top 20% busy)
        usage_counts = sorted(provider_usage.items(), key=lambda x: x[1], reverse=True)
        threshold_idx = int(len(usage_counts) * 0.2)
        congested_providers = set(pid for pid, count in usage_counts[:threshold_idx])

        # 2. （）
        opportunities = self._find_improvement_opportunities(current_solution, congested_providers)
        self.log(f"Found {len(opportunities)} improvement opportunities (including bottleneck release).")
        
        max_passes = self.max_iterations 
        
        for i in range(max_passes):
            improvement_made = False
            self.log(f"--- Optimization Pass {i+1}/{max_passes} ---")
            
            # ： 'bottleneck' ， 'utility'
            opportunities.sort(key=lambda x: 0 if x[0] == 'bottleneck' else 1)
            
            for op_type, user_id, _ in opportunities:
                # (Deep Replan)
                # ，
                # "" ： OR
                if self._try_deep_replan_with_beam_search(current_solution, user_id, op_type, congested_providers):
                    improvement_made = True
            
            if not improvement_made:
                break
                
            # （）
            # ，，
            opportunities = self._find_improvement_opportunities(current_solution, congested_providers)

        return current_solution

    def _find_improvement_opportunities(self, solution, congested_providers):
        """
        [V3 ]，“”
        """
        opportunities = []
        for user_id, plan in solution.items():
            if not plan: continue
            
            #
            avg_price = sum(s['price'] for s in plan) / len(plan)
            avg_quality = sum(s['quality'] for s in plan) / len(plan)
            
            has_bottleneck = False
            has_utility_issue = False
            
            for i, service in enumerate(plan):
                # 1: (Bottleneck)
                # ，，
                if service['provider_id'] in congested_providers:
                    # （）
                    opportunities.append(('bottleneck', user_id, i))
                    has_bottleneck = True
                
                # 2: (Utility) -
                if not has_bottleneck: # ，
                    if service['price'] > avg_price * 1.4: # ，
                        opportunities.append(('high_cost', user_id, i))
                        has_utility_issue = True
                    elif service['quality'] < avg_quality * 0.85:
                        opportunities.append(('low_quality', user_id, i))
                        has_utility_issue = True
            
            # 3: (Time Gap) -
            # ，，
            total_duration = plan[-1]['end_time'] - plan[0]['start_time']
            service_time = sum(s['end_time'] - s['start_time'] for s in plan)
            if total_duration > service_time * 2.0:
                 opportunities.append(('high_wait', user_id, 0))
            
            # 4:  (Long Duration) - ！
            # ，
            for i, service in enumerate(plan):
                service_duration = service['end_time'] - service['start_time']
                # 1.5，
                if service_duration > 1.5:
                    opportunities.append(('long_duration', user_id, i))

        # ：，
        # ：Bottleneck > Long Duration > High Wait > Utility
        unique_opportunities = {}
        for op, uid, idx in opportunities:
            if uid not in unique_opportunities:
                unique_opportunities[uid] = (op, uid, idx)
            else:
                current_op = unique_opportunities[uid][0]
                #
                priority = {'bottleneck': 0, 'long_duration': 1, 'high_wait': 2, 'high_cost': 3, 'low_quality': 4}
                if priority.get(op, 99) < priority.get(current_op, 99):
                    unique_opportunities[uid] = (op, uid, idx)
        
        return list(unique_opportunities.values())

    def _try_deep_replan_with_beam_search(self, solution, user_id, op_type, congested_providers):
        """
         (Deep Replan)
        ， Beam Width，。
        """
        original_plan = solution[user_id]
        current_score = self._calculate_user_plan_value(user_id, original_plan)
        
        # 1. ：
        self._release_capacity(user_id, original_plan)
        
        # 2.
        # Beam Width，“”（）
        original_bw = self.beam_width
        self.beam_width = original_bw + 4 # ：+2+4
        
        try:
            # 3.
            new_plan = self._beam_search(user_id, self.problem.users[user_id]['service_chain'])
            
            #
            self.beam_width = original_bw
            
            # 4. (Acceptance Criteria)
            if new_plan and self._validate_plan(user_id, new_plan):
                new_score = self._calculate_user_plan_value(user_id, new_plan)
                
                accept = False
                
                # A: (Pareto Improvement)
                if new_score > current_score + 1e-6:
                    accept = True
                
                # B: （）， (Altruistic Move)
                # 'bottleneck'
                elif op_type == 'bottleneck':
                    #
                    old_congestion = sum(1 for s in original_plan if s['provider_id'] in congested_providers)
                    new_congestion = sum(1 for s in new_plan if s['provider_id'] in congested_providers)
                    
                    if new_congestion < old_congestion:
                        # 1%
                        if new_score >= current_score * 0.99: 
                            accept = True
                            # self.log(f"User {user_id} moved out of bottleneck. Score change: {current_score:.4f} -> {new_score:.4f}")

                if accept:
                    # ：
                    solution[user_id] = new_plan
                    self._reserve_capacity(user_id, new_plan)
                    return True

            # 5.
            self._reserve_capacity(user_id, original_plan)
            return False
            
        except Exception as e:
            self.log(f"Replan error for user {user_id}: {e}")
            self.beam_width = original_bw
            try:
                self._reserve_capacity(user_id, original_plan)
            except ValueError as e:
                print(f"CRITICAL DEEP FAIL: {e}")
                self.log(f"CRITICAL: Rollback failed deeply for user {user_id}")
            return False


    def _cross_user_swap_optimization(self, solution):
        """
        [SOTA ] (High-Performance Implementation)
         Deepcopy， (Targeted Swap)。
        """
        self.log("Starting Optimized Cross-User Swap...")
        user_ids = list(solution.keys())
        if len(user_ids) < 2: return solution

        # 1. ： (Potential Victims)
        user_utilities = []
        for uid, plan in solution.items():
            if not plan: continue
            # ，
            util = self._calculate_user_plan_value(uid, plan, is_final_evaluation=False)
            user_utilities.append((uid, util))
        
        # ：
        user_utilities.sort(key=lambda x: x[1])
        target_users = [u for u, _ in user_utilities]
        
        swaps_count = 0
        total_evaluations = 0
        
        # 2.
        provider_usage = defaultdict(int)
        for plan in solution.values():
            for s in plan: provider_usage[s['provider_id']] += 1
        busy_providers = set(pid for pid, cnt in provider_usage.items() if cnt > len(user_ids) * 0.2)

        # 3.
        # ，
        max_total_swaps = len(target_users) * 8 
        
        for u1 in target_users:
            if swaps_count > max_total_swaps: break
            
            plan1 = solution[u1]
            if not plan1: continue
            
            # ： N
            # ，，
            attempts = 5 
            candidate_u2s = random.sample(user_ids, min(len(user_ids), attempts))
            
            for u2 in candidate_u2s:
                if u1 == u2: continue
                plan2 = solution[u2]
                if not plan2: continue

                #
                # “”
                swap_made = False
                for idx1, s1 in enumerate(plan1):
                    for idx2, s2 in enumerate(plan2):
                        if s1['service_type'] == s2['service_type'] and s1['provider_id'] != s2['provider_id']:
                            total_evaluations += 1
                            
                            # (Atomic Swap & Evaluation)
                            # ， solution True
                            if self._attempt_swap_and_evaluate(solution, u1, u2, idx1, idx2, s1, s2, busy_providers):
                                swaps_count += 1
                                swap_made = True
                                break # ，
                    if swap_made: break
                if swap_made: break

        self.log(f"Swap Optimization: {swaps_count} swaps performed out of {total_evaluations} evaluations.")
        return solution

    def _attempt_swap_and_evaluate(self, solution, u1, u2, idx1, idx2, s1, s2, busy_providers):
        """
        、。
        ：，。
        """
        # 1.
        plan1 = solution[u1]
        plan2 = solution[u2]
        
        u1_util_old = self._calculate_user_plan_value(u1, plan1, is_final_evaluation=False)
        u2_util_old = self._calculate_user_plan_value(u2, plan2, is_final_evaluation=False)
        old_total_util = u1_util_old + u2_util_old
        
        #
        old_congestion = 0
        if busy_providers:
            old_congestion = (1 if s1['provider_id'] in busy_providers else 0) + \
                             (1 if s2['provider_id'] in busy_providers else 0)

        # 2.
        u1_subchain_old = copy.deepcopy(plan1[idx1:])
        u2_subchain_old = copy.deepcopy(plan2[idx2:])
        
        # 3. (Capacity Release -> Swap -> Reschedule -> Capacity Reserve)
        try:
            # A.
            self._release_capacity(u1, u1_subchain_old)
            self._release_capacity(u2, u2_subchain_old)
            
            # B.
            new_service1 = self._create_swapped_service(u1, plan1, idx1, s2) # u1 gets s2's provider
            new_service2 = self._create_swapped_service(u2, plan2, idx2, s1) # u2 gets s1's provider
            if not new_service1 or not new_service2: raise ValueError("Create service failed")
            
            # C.
            plan1[idx1] = new_service1
            plan2[idx2] = new_service2
            
            # Reschedule U1
            plan1_new_sub = self._reschedule_and_validate_sub_chain(u1, plan1, idx1)
            if not plan1_new_sub: raise ValueError("Reschedule U1 failed")
            
            # Reschedule U2
            plan2_new_sub = self._reschedule_and_validate_sub_chain(u2, plan2, idx2)
            if not plan2_new_sub: raise ValueError("Reschedule U2 failed")
            
            # D.
            plan1[idx1:] = plan1_new_sub
            plan2[idx2:] = plan2_new_sub
            
            # E.
            self._reserve_capacity(u1, plan1_new_sub)
            self._reserve_capacity(u2, plan2_new_sub)
            
            # 4.
            u1_util_new = self._calculate_user_plan_value(u1, plan1, is_final_evaluation=False)
            u2_util_new = self._calculate_user_plan_value(u2, plan2, is_final_evaluation=False)
            new_total_util = u1_util_new + u2_util_new
            
            # 5.
            utility_gain = new_total_util - old_total_util
            
            accept = False
            # A:
            if utility_gain > 1e-6:
                accept = True
            # B: (Congestion Relief)
            elif abs(utility_gain) < 1e-6 and busy_providers:
                 new_congestion = (1 if plan1[idx1]['provider_id'] in busy_providers else 0) + \
                                  (1 if plan2[idx2]['provider_id'] in busy_providers else 0)
                 if new_congestion < old_congestion:
                     accept = True
            
            if accept:
                return True
            else:
                raise ValueError("Utility not improved") #

        except (ValueError, Exception):
            # 6.
            #
            # ： _reserve_capacity ， release ？
            # release 。， release plan subchain
            # plan (lines C & D)， plan1[idx1:] （）
            
            # plan (，)
            try:
                self._release_capacity(u1, plan1[idx1:])
            except: pass
            try:
                self._release_capacity(u2, plan2[idx2:])
            except: pass
            
            # Plan
            plan1[idx1:] = u1_subchain_old
            plan2[idx2:] = u2_subchain_old
            
            # Capacity
            # ，
            try:
                self._reserve_capacity(u1, u1_subchain_old)
                self._reserve_capacity(u2, u2_subchain_old)
            except ValueError as e:
                self.log(f"CRITICAL: Rollback reserve failed: {e}")
                # bug，
            
            return False

    def _try_targeted_reassignment_with_reschedule(self, solution, user_id, service_idx):
        """（）"""
        original_plan = solution[user_id]
        service_to_improve = original_plan[service_idx]
        service_type = service_to_improve['service_type']

        original_score = self._calculate_user_plan_value(user_id, original_plan)
        
        alternative_providers = [p_id for p_id in self.problem.providers 
                            if p_id != service_to_improve['provider_id'] and 
                            service_type in self.problem.providers[p_id].get('service_types', [])]
        if not alternative_providers: return False

        #
        old_subchain = copy.deepcopy(original_plan[service_idx:])
        self._release_capacity(user_id, old_subchain)
        
        best_new_subchain = None
        best_new_score = original_score
        
        try:
            # random.shuffle(alternative_providers)
            # for provider_id in alternative_providers[:8]: #
            sorted_providers = sorted(alternative_providers, 
            key=lambda p_id: (
                -self.problem.providers[p_id]['service_quality'].get(service_type, 0),
                self.problem.providers[p_id]['service_prices'].get(service_type, 999)
            ))
            max_try = min(len(sorted_providers), 8)
            for provider_id in sorted_providers[:max_try]:
                temp_plan = copy.deepcopy(original_plan)
                new_provider = self.problem.providers[provider_id]
                
                temp_plan[service_idx].update({
                    'provider_id': provider_id,
                    'price': new_provider['service_prices'].get(service_type),
                    'quality': new_provider['service_quality'].get(service_type),
                    'rating': new_provider['service_ratings'].get(service_type, 3.0),
                    'location': new_provider['location']
                })
                
                rescheduled_subchain = self._reschedule_and_validate_sub_chain(user_id, temp_plan, service_idx)
                
                if rescheduled_subchain:
                    full_new_plan = temp_plan[:service_idx] + rescheduled_subchain
                    new_score = self._calculate_user_plan_value(user_id, full_new_plan)
                    
                    if new_score > best_new_score + 1e-6:
                        best_new_score = new_score
                        best_new_subchain = rescheduled_subchain
            
            if best_new_subchain:
                #
                original_plan[service_idx:] = best_new_subchain
                self._reserve_capacity(user_id, best_new_subchain)
                return True
            else:
                # ，
                self._reserve_capacity(user_id, old_subchain)
                return False
                
        except Exception:
            #
            try:
                self._reserve_capacity(user_id, old_subchain)
            except ValueError:
                print(f"CRITICAL REASSIGN ROLLBACK FAIL: {user_id}")
                self.log(f"CRITICAL: Rollback failed for user {user_id} in reassignment")
            return False


    # HBS.py ，
    def _calculate_actual_service_duration(self, current_service_info, prev_provider_id, prev_service_type):
        """："""
        return self.get_service_duration(
            current_service_info['provider_id'],
            current_service_info['service_type'],
            prev_provider_id,
            prev_service_type
        )


    # HBS.py ，
    def _reschedule_and_validate_sub_chain(self, user_id, plan, start_idx):
        """
        [SOTA V2]，
        ： (List of services)， plan。
        
        ，。
        """
        # start_idx ，
        new_plan = copy.deepcopy(plan) #
        user = self.problem.users[user_id]
        
        # 1. (Location, Time, Provider)
        if start_idx == 0:
            current_time = user.get('start_time', 0)
            current_location = user.get('start_location')
            prev_provider_id = None
            prev_service_type = None
        else:
            prev_service = new_plan[start_idx - 1]
            current_time = prev_service['end_time']
            current_location = prev_service['location']
            prev_provider_id = prev_service['provider_id']
            prev_service_type = prev_service['service_type']

        # 2. (Ripple Update)
        subchain_result = []
        temp_reserved_services = []  # ，
        
        try:
            for i in range(start_idx, len(new_plan)):
                service = new_plan[i]
                provider_id = service['provider_id']
                service_type = service['service_type']
                provider = self.problem.providers[provider_id]
                
                # A.
                travel_time = self.get_travel_time(current_location, provider.get('location'))
                earliest_start = current_time + travel_time
                
                #
                time_window = provider.get('service_time_windows', {}).get(service_type, {})
                p_start_time = time_window.get('start_time', 0)
                earliest_start = max(earliest_start, p_start_time)
                
                # B.
                actual_duration = self._calculate_actual_service_duration(
                    service, prev_provider_id, prev_service_type
                )
                
                # C.
                available_starts = self._find_possible_start_times(
                    provider_id, service_type, earliest_start,
                    user.get('end_time', 24), actual_duration
                )
                
                if not available_starts:
                    # ：
                    for temp_service in temp_reserved_services:
                        self._release_capacity(user_id, [temp_service])
                    return None
                
                #
                new_start = available_starts[0]
                new_end = new_start + actual_duration
                
                #
                service['start_time'] = new_start
                service['end_time'] = new_end
                service['travel_time_from_prev'] = travel_time
                
                subchain_result.append(service)
                
                # ，
                self._reserve_capacity(user_id, [service])
                temp_reserved_services.append(service)
                
                #
                current_time = new_end
                current_location = provider.get('location')
                prev_provider_id = provider_id
                prev_service_type = service_type
                
            # 3. (End-to-End Check)
            final_end_loc = user.get('end_location')
            if final_end_loc:
                last_service = subchain_result[-1]
                travel_home = self.get_travel_time(last_service['location'], final_end_loc)
                if last_service['end_time'] + travel_home > user.get('end_time', 24) + self.EPSILON:
                    # ：
                    for temp_service in temp_reserved_services:
                        self._release_capacity(user_id, [temp_service])
                    return None

            # 4. ：（）
            for temp_service in temp_reserved_services:
                self._release_capacity(user_id, [temp_service])
            
            return subchain_result
            
        except Exception as e:
            #
            for temp_service in temp_reserved_services:
                self._release_capacity(user_id, [temp_service])
            raise


    def _validate_basic_swap_constraints(self, user1, user2, service1, service2, service_type):
        """"""
        # 1.
        quality_req1 = user1.get('quality_requirements', {}).get(service_type, 0)
        quality_req2 = user2.get('quality_requirements', {}).get(service_type, 0)
        
        if (service2['quality'] < quality_req1 - self.EPSILON or 
            service1['quality'] < quality_req2 - self.EPSILON):
            return False
        
        # 2.
        user1_start = user1.get('start_time', 0)
        user1_end = user1.get('end_time', 24)
        user2_start = user2.get('start_time', 0)
        user2_end = user2.get('end_time', 24)
        
        service_duration1 = service1['end_time'] - service1['start_time']
        service_duration2 = service2['end_time'] - service2['start_time']
        
        #
        if (user1_start + service_duration2 > user1_end + self.EPSILON or
            user2_start + service_duration1 > user2_end + self.EPSILON):
            return False
        
        return True

    def _create_swapped_service(self, user_id, plan, service_idx, template_service):
        """"""
        user = self.problem.users[user_id]
        service_type = template_service['service_type']
        provider_id = template_service['provider_id']
        provider = self.problem.providers[provider_id]
        
        #
        if service_idx > 0:
            prev_service = plan[service_idx - 1]
            current_location = prev_service['location']
            current_time = prev_service['end_time']
        else:
            current_location = user.get('start_location')
            current_time = user.get('start_time', 0)
        
        #
        provider_location = provider.get('location')
        travel_time = self.get_travel_time(current_location, provider_location) if current_location else 0
        
        #
        service_duration = template_service['end_time'] - template_service['start_time']
        
        #
        earliest_start = current_time + travel_time
        
        #
        time_window = provider.get('service_time_windows', {}).get(service_type, {})
        window_end = time_window.get('end_time', float('inf'))
        
        #  _find_possible_start_times
        # optimal_start，
        available_starts = self._find_possible_start_times(
            provider_id, service_type, earliest_start, window_end, service_duration
        )
        
        if not available_starts:
            return None # （）
        
        optimal_start = available_starts[0] #
        optimal_end = optimal_start + service_duration
        
        #
        new_service = {
            'service_type': service_type,
            'provider_id': provider_id,
            'start_time': optimal_start,
            'end_time': optimal_end,
            'price': template_service['price'],
            'quality': template_service['quality'],
            'rating': template_service.get('rating', 3.0),
            'location': provider_location,
            'travel_time_from_prev': travel_time
        }
        
        return new_service

    def _validate_complete_solution(self, solution):
        """（）"""
        for user_id, plan in solution.items():
            if plan and not self._validate_plan(user_id, plan):
                return False
        return True

    def _validate_plan_comprehensive(self, user_id, plan):
        """（）"""
        if not plan:
            return False
        
        user = self.problem.users[user_id]
        
        # 1.
        expected_services = set(user.get('service_chain', []))
        provided_services = set(service['service_type'] for service in plan)
        if expected_services != provided_services:
            return False
        
        # 2.
        user_start = user.get('start_time', 0)
        user_end = user.get('end_time', float('inf'))
        
        if plan[0]['start_time'] < user_start - self.EPSILON:
            return False
        if plan[-1]['end_time'] > user_end + self.EPSILON:
            return False
        
        # 3.
        for i in range(len(plan) - 1):
            current_service = plan[i]
            next_service = plan[i + 1]
            
            #
            travel_time = self.get_travel_time(current_service['location'], next_service['location'])
            required_transition_time = current_service['end_time'] + travel_time
            
            if next_service['start_time'] < required_transition_time - self.EPSILON:
                return False
        
        # 4.
        total_cost = sum(service['price'] for service in plan)
        if total_cost > user.get('budget', float('inf')) + self.EPSILON:
            return False
        
        # 5.
        for service in plan:
            service_type = service['service_type']
            required_quality = user.get('quality_requirements', {}).get(service_type, 0)
            if service['quality'] < required_quality - self.EPSILON:
                return False
        
        return True


    def _calculate_chance_score(self, provider):
        """
        [ V4] H(j)。
        （），。
        """
        # λ (lambda) ，
        lambda_N = 0.5 #
        lambda_I = 0.5 #

        # --- ： ---
        
        if provider.get('provider_lifecycle') == 'newbie':
            # === ：  ===
            
            # ，，
            # （）
            return lambda_N * 1.0

        else:
            # === ： ===
            
            # 1. “” (rating)
            # 3.0，
            MIN_RATING_FOR_IDLE = 3.0
            rating = self._get_provider_average_rating(provider)
            if rating < MIN_RATING_FOR_IDLE:
                return 0.0 # ，

            # 2.
            idle_days = provider.get('last_order_days_ago', 0)
            idle_score = lambda_I * math.tanh((idle_days / 30.0) * 2)
            return idle_score

    def _calculate_loyalty_score(self, provider):
            """
            [ V2] L(j)。
            。
            """
            # λ (lambda) ，
            lambda_O = 0.5
            lambda_A = 0.3
            lambda_D = 0.2

            # 1. “”（）
            total_orders = provider.get('total_orders', 0)
            age_days = provider.get('provider_age_days', 0)
            recent_active_days = provider.get('recent_active_days', 0)
            
            order_score = lambda_O * math.log1p(total_orders / 10.0)
            stability_score = lambda_A * min(1.0, age_days / 365.0)
            activity_score = lambda_D * (recent_active_days / 30.0)
            
            base_activity_score = math.tanh(order_score + stability_score + activity_score)

            # 2. “”
            #
            # [1, 5][0, 1.25]，4，3

            avg_rating = self._get_provider_average_rating(provider)
            quality_multiplier = (avg_rating - 1.0) / 4.0 # [0, 1]

            # 3. = *
            final_score = base_activity_score * quality_multiplier            
            return final_score

    #
    def _get_available_providers(self, service_type):
        """"""
        available = []
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            if service_type in provider.get('service_types', []):
                available.append({**provider, 'provider_id': provider_id})
        return available

    def _count_providers_in_time_window(self, service_type, start_time, end_time):
        """"""
        count = 0
        for provider in self.problem.providers.values():
            if service_type in provider.get('service_types', []):
                #
                time_window = provider.get('service_time_windows', {}).get(service_type, {})
                provider_start = time_window.get('start_time', 0)
                provider_end = time_window.get('end_time', 24)
                
                #
                if not (end_time <= provider_start or start_time >= provider_end):
                    count += 1
        return count

    def _can_swap_services(self, user1_id, user2_id, service1, service2):
        """"""
        return service1['service_type'] == service2['service_type']

    def _find_alternative_providers(self, service_type, current_provider_id, user_id):
        """"""
        alternatives = []
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            if (provider_id != current_provider_id and 
                service_type in provider.get('service_types', [])):
                alternatives.append(provider_id)
        return alternatives

    def _create_replacement_service(self, original_service, new_provider_id, user_id, service_idx, plan):
        """"""
        new_provider = self.problem.providers[new_provider_id]
        service_type = original_service['service_type']
        
        # ，
        return {
            'service_type': service_type,
            'provider_id': new_provider_id,
            'start_time': original_service['start_time'],
            'end_time': original_service['end_time'],
            'price': new_provider.get('pricing', {}).get(service_type, original_service['price']),
            'quality': new_provider.get('quality', {}).get(service_type, original_service['quality']),
            'rating': new_provider.get('rating', original_service.get('rating', 3.0)),
            'location': new_provider.get('location', original_service['location']),
            'travel_time_from_prev': original_service.get('travel_time_from_prev', 0)
        }

    def _generate_plans_with_capacity_awareness(self, ordering, users_to_plan):
        """"""
        plans = {}
        for user_id in ordering:
            plan = self._generate_plan_for_user(user_id)
            if plan and self._validate_plan(user_id, plan):
                plans[user_id] = plan
                self._reserve_capacity(user_id, plan)
        return plans

    def _generate_plan_for_user(self, user_id):
        """（）"""
        user = self.problem.users[user_id]
        service_chain = user.get('service_chain', [])
        # return self.greedy_core._generate_plan_for_user(user_id)
        return self._beam_search(user_id, service_chain)

    def _log_validation_stats(self):
        """"""
        stats = self.validation_stats
        total_attempts = stats['total_swap_attempts']
        if total_attempts > 0:
            success_rate = stats['successful_swaps'] / total_attempts
            self.log(f"Swap validation stats - Success: {stats['successful_swaps']}/{total_attempts} ({success_rate:.1%})")
        
        neighbor_attempts = stats['total_neighbor_attempts']
        if neighbor_attempts > 0:
            neighbor_success_rate = stats['successful_neighbors'] / neighbor_attempts
            self.log(f"Neighbor generation success rate: {stats['successful_neighbors']}/{neighbor_attempts} ({neighbor_success_rate:.1%})")

    def log(self, message):
        """"""
        if self.debug:
            print(f"[ImprovedHBS] {message}")
    
    # =========================================================================
    #  (Post-Processing Time Compression)
    # ：，
    # =========================================================================