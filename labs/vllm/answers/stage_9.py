"""A simple answer for stage 9, written for this course. verify.py proves that it passes."""
# These blocks belong inside Scheduler.schedule, so this file is never run by itself.
# ruff: noqa

# >>> stage 9, the size of the chunk: start of your code
if long_prefill_token_threshold > 0:
    num_new_tokens = min(num_new_tokens, long_prefill_token_threshold)
if num_new_tokens > request_token_budget and not self.scheduler_config.enable_chunked_prefill:
    break
num_new_tokens = min(num_new_tokens, request_token_budget)
# <<< stage 9, the size of the chunk: end of your code

# >>> stage 9, let it in: start of your code
num_scheduled_tokens[request_id] = num_new_tokens
token_budget -= num_new_tokens
input_budget -= num_new_tokens
request.status = RequestStatus.RUNNING
request.num_computed_tokens = num_computed_tokens
# <<< stage 9, let it in: end of your code
