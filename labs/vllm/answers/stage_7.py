"""A simple answer for stage 7, written for this course. verify.py proves that it passes."""


class Scheduler:
    def _preempt_request(self, request, timestamp, drop_stale_output=False):
        self._free_request_blocks(request)
        request.status = RequestStatus.PREEMPTED  # noqa: F821
        request.num_computed_tokens = 0
        request.num_preemptions += 1
        self._num_preempted_reqs += 1
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)
