# วาทยากร (Conductor) frontend

Start the backend as described in [backend/README.md](../backend/README.md),
then run `npm install` and `npm run dev` in this directory. Open the localhost
address printed by Vite in Chrome. The browser needs camera permission for the
sign input and network access to download MediaPipe assets. No conversation
video is saved by default.

The camera, conversation, history, and settings screens use the interface from
`thai-sign-translator`. The screens connect to this project's Conductor backend.
History shows confirmed sign translations and sent messages from the currently
open page. Reloading the page clears that history.

The default backend has no available sign-translation adapter; the camera view
can be opened to check framing but does not produce a translation. Spoken input
is enabled only when the backend reports that the optional transcription
dependency is available. A transcript appears in the text box for the user to
check before sending. Typing works without transcription. The reply is shown as
text in the conversation.

The research adapter processes a bounded segment when capture ends; this is not
a validated streaming Thai sign-language translator. A draft is clearly marked,
only confirmed sign messages have a read-aloud button, and an unavailable result
stays visible in the conversation after capture stops. Frame-rate, latency,
accessibility and meaning require testing on a real demo setup with users.

After stopping a camera session, open **สถิติช่วงล่าสุด** to inspect the
browser presentation gaps, server queue drops and timing of the final server
reply. The browser's frame index comes from `requestVideoFrameCallback()` and
starts at the first callback observed after landmark tracking is ready. Gaps
include intentional sampling, busy tracking and missed callbacks up to the
frame referenced by the final reply. A browser using the animation callback
fallback can still send landmarks and shows presentation metrics as unavailable.
The frame-to-reply timer starts at submission for composition in the browser.
The stop-to-reply timer starts at the stop action. Both end when the browser
receives the reply. Camera exposure time and screen paint time are outside these
measurements.

Run `npm run build` for the TypeScript/build check and `npm test` for the
conversation-message and video-frame tests. The test command uses Node's built-in TypeScript
support (verified with Node 24). Backend tests are documented separately.
