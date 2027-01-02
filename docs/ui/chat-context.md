# Bounded conversation transport

A long conversation remains visible in the transcript and can be saved locally if the user has enabled that option; the browser does not delete earlier turns to make a request fit. The runtime's existing chat-request size limit is 32 KiB.

The browser measures the UTF-8 size of the exact JSON body (including the retrieval setting and any one-shot validated attachment). It always includes the user's current message and retains a contiguous suffix of the most recent complete user/assistant turn pairs that fits the cap. It does not split a turn or truncate the current message or attachment. For native Gemma, it may select an older relevant complete pair in place of a larger or less relevant one, retaining no more than eight historical pairs. Failed, stopped, and partial responses remain visible but are not treated as complete history. A notice on the response identifies when earlier complete turns were not sent. Oversized current input is rejected before the request and can be edited.

This is not unlimited context, a change to the model's context window, or a change to any server size limit. The native runtime may independently restrict the token budget further, with a separate visible notice when it does so. No external upload, new dependency, or new chat-stream contract field is introduced.

The normal local browser inactivity window is 120 seconds. For an explicit code or long-answer request (excluding brief requests and local attachments), it permits up to 330 seconds without a frame so a bounded extended-generation server can finish buffered verification. A custom fixture timeout is unchanged. User cancellation remains immediate; this does not remove server-side time or token limits.
