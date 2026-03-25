import random
import math
import copy
import time
import numpy as np
from collections import defaultdict


class GlobalGreedyServicePlanGenerator:
    """Global greedy service plan generator with capacity-aware scheduling."""
    
    def __init__(self, problem, debug=True, scoring_strategy='basic', selection_strategy='deterministic'):
        self.problem = problem
        self.debug = debug
        self.EPSILON = 1e-6
        self.time_resolution = problem.time_resolution
        
        # === Configuration: Scoring strategy ===
        self.scoring_strategy = scoring_strategy
        self.selection_strategy = selection_strategy
        
        # Default equal weights including travel_cost
        self.scoring_weights = {
            'quality': 0.20,
            'price': 0.20,
            'rating': 0.20,
            'time': 0.20,
            'travel_cost': 0.20,
        }
        
        # Selection parameters
        self.selection_params = {
            'temperature': 0.25,
            'threshold': 0.05,
            'top_k': 5
        }
        
        # === State: Provider capacity tracking ===
        self.provider_status = {}
        self.reserved_capacity = {}
        self.initialize_provider_status()
        
        # Precompute service scarcity
        self.service_scarcity = self._precompute_service_scarcity()
        
        # Cache for travel times
        self.travel_time_cache = {}
        
        # Cache for service durations
        self.service_duration_cache = {}

    # --- Helper: Slot conversion ---
    def _val_to_slot_floor(self, value):
        """Convert time value to slot index (floor)."""
        return int(math.floor(value / self.time_resolution + self.EPSILON))

    def _val_to_slot_ceil(self, value):
        """Convert time value to slot index (ceil)."""
        return int(math.ceil(value / self.time_resolution - self.EPSILON))

    def log(self, message):
        """Print debug message."""
        if self.debug:
            print(f"[FixedGreedyGenerator] {message}")
    
    def initialize_provider_status(self):
        """Initialize provider status and capacity tracking."""
        self.provider_status = {}
        self.reserved_capacity = {}
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            self.provider_status[provider_id] = {}
            self.reserved_capacity[provider_id] = {}
            
            for service_type in provider['service_types']:
                time_window = provider['service_time_windows'].get(service_type, {})
                if not time_window:
                    continue
                    
                max_capacity = provider['service_capacities'].get(service_type, 0)
                overbooking = provider['service_overbooking'].get(service_type, 1.0)
                
                # Initialize reserved capacity as defaultdict
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
                
                # Load pre-existing confirmed usage
                confirmed_usage = provider.get('current_capacity_usage', {}).get(service_type, {})
                
                # Store provider status
                self.provider_status[provider_id][service_type] = {
                    'time_window': time_window,
                    'max_capacity': max_capacity,
                    'overbooking_factor': overbooking,
                    'confirmed_usage': confirmed_usage,
                    'unavailable_intervals': []
                }
        
        # Calculate initial unavailable intervals
        self.update_unavailable_intervals()

    def _is_capacity_sufficient(self, provider_id, service_type, start_time, end_time):
        """
        Check if provider has sufficient capacity in the given time range.
        Checks both reserved_capacity (new bookings) and confirmed_usage (pre-existing).
        """
        # 1. Get effective capacity
        provider_status = self.provider_status[provider_id][service_type]
        max_cap = provider_status['max_capacity'] * provider_status['overbooking_factor']
        
        # 2. Convert to slot range
        start_slot = self._val_to_slot_floor(start_time)
        end_slot = self._val_to_slot_ceil(end_time)
        
        # 3. Get usage maps
        # (A) New reservations
        reserved_map = self.reserved_capacity.get(provider_id, {}).get(service_type, {})
        # (B) Pre-existing confirmed usage
        confirmed_map = provider_status['confirmed_usage']
        
        # 4. Check each slot
        for slot in range(start_slot, end_slot):
            current_load = 0
            
            # Add new reservations
            current_load += reserved_map.get(slot, 0)
            
            # Add confirmed usage (using int keys)
            if confirmed_map:
                 current_load += confirmed_map.get(slot, 0) 
                 
            if current_load >= max_cap:
                return False  # Capacity exceeded
                
        return True

    def update_unavailable_intervals(self):
        """Update unavailable intervals for all providers/services."""
        for provider_id in self.provider_status:
            for service_type in self.provider_status[provider_id]:
                provider_status = self.provider_status[provider_id][service_type]
                confirmed_usage = provider_status['confirmed_usage']
                reserved_usage = self.reserved_capacity.get(provider_id, {}).get(service_type, {})
                
                # Total usage = confirmed + reserved
                total_usage_slots = defaultdict(int)

                # 1. Confirmed usage (may have float keys)
                for t, usage in confirmed_usage.items():
                    if isinstance(t, int):
                        slot = t
                    else:
                        slot = self._val_to_slot_floor(float(t))
                    total_usage_slots[slot] += usage

                # 2. Reserved usage (int keys)
                for slot, usage in reserved_usage.items():
                    total_usage_slots[slot] += usage
                
                max_capacity = provider_status['max_capacity']
                overbooking_factor = provider_status['overbooking_factor']
                time_window = provider_status['time_window']
                
                # Compute unavailable intervals
                unavailable_intervals = self._compute_unavailable_intervals(
                    total_usage_slots, 
                    max_capacity, 
                    overbooking_factor, 
                    time_window
                )
                
                provider_status['unavailable_intervals'] = unavailable_intervals
    
    def _compute_unavailable_intervals(self, total_usage_slots, max_capacity, overbooking_factor, time_window):
        """Compute time intervals where capacity is fully utilized."""
        if not total_usage_slots:
            return []
            
        effective_capacity = max_capacity * overbooking_factor
        
        # 1. Determine relevant slot range from time window
        start_time = time_window.get('start_time', 0)
        end_time = time_window.get('end_time', float('inf'))
        
        window_start_slot = self._val_to_slot_floor(start_time)
        window_end_slot = self._val_to_slot_ceil(end_time) 
        
        # 2. Find overloaded slots
        overloaded_slots = []
        relevant_slots = sorted([s for s in total_usage_slots.keys() 
                            if window_start_slot <= s < window_end_slot])
                            
        for slot in relevant_slots:
            if total_usage_slots[slot] >= effective_capacity:
                overloaded_slots.append(slot)
        
        if not overloaded_slots:
            return []

        # 3. Merge consecutive overloaded slots into ranges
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
        """Precompute scarcity index for each service type."""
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
                        
                        effective_capacity = window_duration * max_capacity * overbooking
                        total_capacity += effective_capacity
            
            if available_providers == 0 or total_capacity == 0:
                scarcity[service_type] = float('inf')
            else:
                scarcity[service_type] = 1.0 / (available_providers * total_capacity)
        
        return scarcity
    
    def get_travel_time(self, from_location, to_location):
        """Get cached travel time between two locations."""
        if not from_location or not to_location:
            return 0
            
        cache_key = (tuple(from_location), tuple(to_location))
        if cache_key in self.travel_time_cache:
            return self.travel_time_cache[cache_key]
        
        travel_time = self.problem.calculate_travel_time(from_location, to_location)
        self.travel_time_cache[cache_key] = travel_time
        return travel_time
    
    def get_service_duration(self, provider_id, service_type, prev_provider_id=None, prev_service_type=None):
        """Calculate service duration with collaborative efficiency."""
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
        
        reduction_factor = 0.0
        if 'service_reduction_factors' in provider:
            if isinstance(provider['service_reduction_factors'], dict):
                reduction_factor = provider['service_reduction_factors'].get(service_type, 0.0)
            elif isinstance(provider['service_reduction_factors'], (int, float)):
                reduction_factor = float(provider['service_reduction_factors'])
        
        actual_duration = base_duration * (1.0 - collaboration_efficiency * reduction_factor)
        self.service_duration_cache[cache_key] = actual_duration
        return actual_duration
    
    def generate_plans(self, users_to_plan=None):
        """Generate plans for all users using greedy assignment."""
        if users_to_plan is None:
            users_to_plan = list(self.problem.users.keys())
        
        self.log(f"Planning for {len(users_to_plan)} users")
        
        # Reset provider status
        self.initialize_provider_status()
        
        plans = {}
        for user_id in users_to_plan:
            self.log(f"Planning for user {user_id}")
            plan = self._generate_plan_for_user(user_id)
            
            if plan and self._validate_plan(user_id, plan):
                self.log(f"User {user_id} plan accepted, {len(plan)} services assigned")
                plans[user_id] = plan
                # Reserve capacity for accepted plan
                self._reserve_capacity(user_id, plan)
            else:
                self.log(f"User {user_id} plan rejected")
        
        self.log(f"Complete: {len(plans)}/{len(users_to_plan)} users planned successfully")
        return plans
    
    def _prioritize_users(self, users_to_plan):
        """Prioritize users based on constraint tightness."""
        priorities = []
        
        for user_id in users_to_plan:
            user = self.problem.users[user_id]
            service_chain = user['service_chain']
            
            score = 0
            
            # 1. Service chain length (longer = higher priority)
            chain_length = len(service_chain)
            score += 3 * chain_length
            
            # 2. Service scarcity
            scarcity_sum = sum(self.service_scarcity.get(s, 10) for s in service_chain)
            score += 2 * min(10, scarcity_sum)
            
            # 3. Time window tightness
            time_window = user.get('end_time', float('inf')) - user.get('start_time', 0)
            if 0 < time_window < 10:
                score += 4 * (10 / time_window)
            
            # 4. Quality requirements
            avg_quality_req = sum(user.get('quality_requirements', {}).get(s, 0) for s in service_chain) / max(1, len(service_chain))
            score += 1 * (avg_quality_req * 10)
            
            priorities.append((user_id, score))
        
        priorities.sort(key=lambda x: x[1], reverse=True)
        return [user_id for user_id, _ in priorities]
    
    def _generate_plan_for_user(self, user_id):
        """Generate a service plan for a single user."""
        user = self.problem.users[user_id]
        service_chain = user['service_chain']
        quality_requirements = user.get('quality_requirements', {})
        budget = user.get('budget', float('inf'))
        start_time = user.get('start_time', 0)
        end_time = user.get('end_time', float('inf'))
        start_location = user.get('start_location', None)
        end_location = user.get('end_location', None)
        
        plan = []
        current_time = start_time
        current_location = start_location
        remaining_budget = budget
        prev_provider_id = None
        prev_service_type = None
        
        # Process each service in the chain sequentially
        for service_idx, service_type in enumerate(service_chain):
            quality_req = quality_requirements.get(service_type, 0)
            is_last = (service_idx == len(service_chain) - 1)
            
            # Find the best provider for this service
            best_option = self._find_best_service_option(
                service_type, user_id, quality_req, remaining_budget,
                current_time, current_location,
                prev_provider_id, prev_service_type,
                end_time if is_last else None,
                end_location if is_last else None, plan
            )
            
            if not best_option:
                # No feasible provider found, plan fails
                return None
            
            # Add to plan
            plan.append(best_option)
            remaining_budget -= best_option['price']        
            
            # Update state
            current_time = best_option['end_time']
            current_location = best_option['location']
            prev_provider_id = best_option['provider_id']
            prev_service_type = service_type
        
        return plan
    
    def _find_best_service_option(self, service_type, user_id, quality_req, max_budget,
                                current_time, current_location,
                                prev_provider_id, prev_service_type,
                                end_time, end_location, plan_so_far):
        """Find the best provider for a given service type."""
        best_option = None
        best_score = float('-inf')
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            # Check if provider offers this service type
            if service_type not in provider['service_types']:
                continue
                
            quality = provider['service_quality'].get(service_type, 0)
            if quality < quality_req - self.EPSILON:
                continue
                
            price = provider['service_prices'].get(service_type, float('inf'))            
            if price > max_budget + self.EPSILON:
                continue
            
            # Check provider availability
            provider_status = self.provider_status.get(provider_id, {}).get(service_type, {})
            if not provider_status:
                continue
                
            time_window = provider_status['time_window']
            window_start = time_window.get('start_time', 0)
            window_end = time_window.get('end_time', float('inf'))
            
            # Calculate travel time and earliest arrival
            provider_location = provider['location']
            travel_time = self.get_travel_time(current_location, provider_location)
            earliest_arrival = current_time + travel_time
            
            if earliest_arrival >= window_end - self.EPSILON:
                continue
            
            # Calculate service duration
            service_duration = self.get_service_duration(
                provider_id, service_type, prev_provider_id, prev_service_type
            )
            
            # Check time feasibility
            latest_end = window_end
            if end_time is not None and end_location is not None:
                travel_to_end = self.get_travel_time(provider_location, end_location)
                latest_end = min(end_time - travel_to_end, window_end)
            
            if earliest_arrival + service_duration > latest_end + self.EPSILON:
                continue
            
            # === Capacity-aware scheduling ===
            possible_start_times = self._find_possible_start_times(
                provider_id, service_type, earliest_arrival, latest_end,
                service_duration
            )
            
            if not possible_start_times:
                continue
            
            # Use the earliest feasible start time
            start_t = possible_start_times[0]
            end_t = start_t + service_duration

            if not self._is_capacity_sufficient(provider_id, service_type, start_t, end_t):
                continue            
            
            # Get rating
            rating = provider['service_ratings'].get(service_type, 3.0)
            
            # Build option
            option = {
                'service_type': service_type,
                'provider_id': provider_id,
                'start_time': start_t,
                'end_time': end_t,
                'price': price,
                'quality': quality,
                'rating': rating,
                'location': provider_location,
                'travel_time_from_prev': travel_time
            }
            
            # === Score the option ===
            score = self._calculate_option_score(option, user_id, max_budget, current_time, plan_so_far)            
            if score > best_score:
                best_option = option
                best_score = score
        
        return best_option
    
    def _calculate_option_score(self, option, user_id, remaining_service_budget, current_time, plan_so_far):
        """Calculate multi-criteria score for a service option."""
        user = self.problem.users[user_id]
        weights = self.scoring_weights
        # 1. Price score
        price_score = 1.0 - min(1.0, option['price'] / max(1, remaining_service_budget))

        # 2. Quality score (capped at 1.5, normalized to [0, 1])
        quality_req = user.get('quality_requirements', {}).get(option['service_type'], 0)
        quality_ratio = option['quality'] / max(quality_req, 0.1)
        quality_score = min(1.5, quality_ratio) / 1.5

        # 3. Rating score
        rating_score = (option.get('rating', 3.0) - 1.0) / 4.0

        # 4. Time score
        user_end_time = user.get('end_time', self.problem.day_hours)
        remaining_time_window = max(self.EPSILON, user_end_time - current_time)

        # Include travel time, wait time, and service duration
        wait_time = max(0, option['start_time'] - (current_time + option['travel_time_from_prev']))
        service_duration = option['end_time'] - option['start_time']
        marginal_time_cost = option['travel_time_from_prev'] + wait_time + service_duration

        time_score = 1.0 - min(1.0, marginal_time_cost / remaining_time_window)

        # 5. Travel cost score - cumulative approach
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
        
        # Weighted sum
        final_score = (
            weights.get('price', 0.20) * price_score +
            weights.get('quality', 0.20) * quality_score +
            weights.get('rating', 0.20) * rating_score +
            weights.get('time', 0.20) * time_score +
            weights.get('travel_cost', 0.20) * travel_cost_score
        )
        return max(0, final_score)

    def _find_possible_start_times(self, provider_id, service_type, earliest_arrival, latest_end, service_duration):
        """Find feasible start times considering capacity constraints."""
        provider_status = self.provider_status[provider_id][service_type]
        unavailable_ranges = provider_status['unavailable_intervals']
        
        latest_possible_start_time = latest_end - service_duration
        if earliest_arrival > latest_possible_start_time + self.EPSILON:
            return []

        start_search_slot = self._val_to_slot_floor(earliest_arrival)
        end_search_slot_limit = self._val_to_slot_floor(latest_possible_start_time)

        available_starts = []
        unavailable_ranges.sort(key=lambda x: x[0])
        current_slot = start_search_slot
        has_checked_earliest = False

        while current_slot <= end_search_slot_limit:
            if not has_checked_earliest:
                current_try_time = earliest_arrival
                has_checked_earliest = True
            else:
                current_try_time = current_slot * self.time_resolution
                if current_try_time < earliest_arrival - self.EPSILON:
                    current_slot += 1
                    continue
            
            if current_try_time > latest_possible_start_time + self.EPSILON:
                break

            # Check if service duration fits without conflicts
            absolute_end_time = current_try_time + service_duration
            needed_start_slot = self._val_to_slot_floor(current_try_time)
            needed_end_slot = self._val_to_slot_ceil(absolute_end_time)
            
            # Check against unavailable ranges
            is_conflict = False
            next_jump_slot = current_slot + 1 
            
            for u_start, u_end in unavailable_ranges:
                if u_end <= needed_start_slot: continue
                if u_start >= needed_end_slot: break
                
                if max(needed_start_slot, u_start) < min(needed_end_slot, u_end):
                    is_conflict = True
                    if u_end > next_jump_slot:
                        next_jump_slot = u_end
                    break
            
            if not is_conflict:
                available_starts.append(current_try_time)
                # Return first feasible start time (greedy)
                return available_starts 
            else:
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
                
            return True


    def _reserve_capacity(self, user_id, plan):
        """Reserve capacity for an accepted plan."""
        for service in plan:
            provider_id = service['provider_id']
            service_type = service['service_type']
            start_time = service['start_time']
            end_time = service['end_time']
            
            if provider_id not in self.reserved_capacity:
                self.reserved_capacity[provider_id] = {}
            if service_type not in self.reserved_capacity[provider_id]:
                self.reserved_capacity[provider_id][service_type] = defaultdict(int)
            
            # Reserve each slot
            start_slot = self._val_to_slot_floor(start_time)
            end_slot = self._val_to_slot_ceil(end_time)
            
            for slot in range(start_slot, end_slot):
                self.reserved_capacity[provider_id][service_type][slot] += 1
        
        self.update_unavailable_intervals()


    def reset_all_reservations(self):
        """Reset all reservations to initial state."""
        for provider_id in self.reserved_capacity:
            for service_type in self.reserved_capacity[provider_id]:
                self.reserved_capacity[provider_id][service_type] = {}
        
        # Update unavailable intervals
        self.update_unavailable_intervals()
        
        # Recompute available time windows
        self.available_time_windows = self._precompute_available_time_windows()
        
        self.log("All reservations reset")
    
    def _precompute_available_time_windows(self):
        """Precompute available time windows for all providers."""
        available_windows = {}
        provider_items = sorted(self.problem.providers.items())
        for provider_id, provider in provider_items:
            available_windows[provider_id] = {}
            
            for service_type in provider['service_types']:
                time_window = provider['service_time_windows'].get(service_type, {})
                if not time_window:
                    continue
                
                start_time = time_window.get('start_time', 0)
                end_time = time_window.get('end_time', float('inf'))
                
                # Get unavailable intervals
                provider_status = self.provider_status.get(provider_id, {}).get(service_type, {})
                unavailable_intervals = provider_status.get('unavailable_intervals', [])
                
                # Compute available windows by subtracting unavailable intervals
                if not unavailable_intervals:
                    available_windows[provider_id][service_type] = [(start_time, end_time)]
                else:
                    available = []
                    current_start = start_time
                    
                    for unavail_start, unavail_end in sorted(unavailable_intervals):
                        if current_start < unavail_start:
                            available.append((current_start, unavail_start))
                        current_start = unavail_end
                    
                    if current_start < end_time:
                        available.append((current_start, end_time))
                    
                    available_windows[provider_id][service_type] = available
        
        return available_windows

    def _release_capacity(self, user_id, services):
        """Release reserved capacity for a set of services."""
        for service in services:
            provider_id = service['provider_id']
            service_type = service['service_type']
            start_time = service['start_time']
            end_time = service['end_time']
            
            if (provider_id in self.reserved_capacity and 
                service_type in self.reserved_capacity[provider_id]):
                
                res = self.time_resolution
                start_slot = math.floor(start_time / res) * res
                end_slot = math.ceil(end_time / res) * res
                
                for t in np.arange(start_slot, end_slot + res, res):
                    t_rounded = round(t / res) * res
                    if t_rounded in self.reserved_capacity[provider_id][service_type]:
                        current_count = self.reserved_capacity[provider_id][service_type][t_rounded]
                        if current_count > 1:
                            self.reserved_capacity[provider_id][service_type][t_rounded] -= 1
                        else:
                            del self.reserved_capacity[provider_id][service_type][t_rounded]

        # Update unavailable intervals after releasing
        if hasattr(self, 'update_unavailable_intervals'):
            self.update_unavailable_intervals()

    def _get_plan_cost_and_duration(self, plan, user_data):
        """Calculate plan cost, effective duration, and total travel time."""
        if not plan: return 0, 0, 0
        
        total_service_price = sum(s['price'] for s in plan)
        total_travel_time = 0
        start_loc, end_loc = user_data.get('start_location'), user_data.get('end_location')
        
        # Sum travel times along the service chain
        current_loc = start_loc
        for service in plan:
            travel_time = self.get_travel_time(current_loc, service['location'])
            total_travel_time += travel_time
            current_loc = service['location']
        total_travel_time += self.get_travel_time(current_loc, end_loc)
        
        # Total cost (service price + travel cost)
        total_travel_cost = self.problem.time_cost_coefficient * total_travel_time
        total_cost = total_service_price + total_travel_cost

        # Effective duration (including travel to first and from last service)
        travel_to_first = self.get_travel_time(start_loc, plan[0]['location'])
        travel_from_last = self.get_travel_time(plan[-1]['location'], end_loc)
        effective_duration = (plan[-1]['end_time'] - plan[0]['start_time']) + travel_to_first + travel_from_last
        
        return total_cost, effective_duration, total_travel_time
    
