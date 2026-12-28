"""A simple answer for stage 8, written for this course. verify.py proves that it passes."""
# These blocks belong inside Scheduler.schedule, so this file is never run by itself.
# ruff: noqa

# >>> stage 8, how many tokens: start of your code
num_new_tokens = request.num_tokens_with_spec - request.num_computed_tokens
if long_prefill_token_threshold > 0:
    num_new_tokens = min(num_new_tokens, long_prefill_token_threshold)
num_new_tokens = min(num_new_tokens, token_budget, input_budget)
# <<< stage 8, how many tokens: end of your code

# >>> stage 8, who loses: start of your code
if self.policy == SchedulingPolicy.PRIORITY:
    preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
else:
    preempted_req = self.running[-1]
# <<< stage 8, who loses: end of your code

# >>> stage 8, write it down: start of your code
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
input_budget -= num_new_tokens
req_index += 1
# <<< stage 8, write it down: end of your code
