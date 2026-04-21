# Email draft — Dexterity Foresight API Challenge organisers

Suggested recipient: `foresight-api-challenge@dexterity.ai` (referenced in the
challenge landing page; confirm from your signup email if different).

The draft below is written to be concise, specific, and reproducible — each
question cites either a documented behaviour or concrete game IDs, so the
support team can investigate without a back-and-forth. Edit freely before
sending; nothing below is secret.

---

**Subject:** Foresight API Challenge — clarifications on compete-mode behaviour (account: Rahul Sha)

Hi Foresight Challenge team,

I'm participating in the Foresight API Challenge under the display name
**Rahul Sha** (API key prefix `dk_90a5…`). I've hit a few situations in compete
mode that don't match the public docs and would appreciate clarification so
I can tune my agent against the intended rules rather than guessing.

Please note all the questions refer to compete mode specifically. Dev mode
behaviour matches the documented spec.

**1. Per-game wall-clock / placement limit.**
Across a dozen compete games this week, games consistently ended at
**55 – 90 placements and ~3 – 7 minutes wall time**, never running to
completion (the API offers ~915 boxes per game). Two failure modes recurred:

* `invalid_game_id` (HTTP 404) returned for the *next* `/place` request, even
  though the previous response had `game_status: "in_progress"`
  (example: `g_c32ee38aa1dd`, `g_9d708a638d05`, `g_7b28defac4fd`).
* Read timeout: the server took > 30 s to respond to `/place` by around
  placement 70 – 90 (example: `g_210f93fd25cf`).

The public docs list only `unstable` and `player_stop` as termination
reasons. Is there an **undocumented server-side time limit, idle timeout, or
max-placements-per-game**? If so, can you share the numbers so we can target
stopping before they fire? If not, what is the intended interpretation of a
404 mid-game? Does the score at the last successful `/place` stand?

**2. Per-`/place` latency growth within a game.**
Server-reported `decision_latency_ms` stays flat at ~170 ms across a game,
but end-to-end wall time climbs from ~500 ms at placement 1 to
**~9 s by placement 70**. Our HTTP session reuses a connection, we send no
parallel requests, and raw `/health`/`/my-games` RTT is 200 – 600 ms.
Is there per-game queueing or serialisation that grows with placement count?
If so, is there a recommended pacing or concurrency pattern?

**3. `duplicate_placement` (HTTP 409).**
We saw `"This box was already placed by a concurrent request"` returned for
a fresh box ID we'd only sent once (example: game `g_fb980ce88e48`, box
`1767893615025856293`). We now never retry POST `/place`, which eliminated
our own double-send paths — but the message suggests the server itself saw a
duplicate. Is there a race in how the API finalises a placement vs. exposing
the next `current_box` on the response? Any guidance on how fast a client is
allowed to send the next `/place` after receiving a response?

**4. `POST /challenge/api/display-name`.**
We were able to set our leaderboard display name with
`POST /challenge/api/display-name` carrying a JSON body `{"api_key": "…",
"display_name": "Rahul Sha"}` and confirmed via `GET /my-games`. This
endpoint isn't in the public reference. Is it the **official** way to set
the leaderboard name? Is there a character limit or allowed-character set
we should respect?

**5. How `iqm_density_compete` is computed.**
`GET /my-games` returns `summary.iqm_density_compete`. The docs say the
leaderboard ranks on **IQM over the most recent 50 games**. A few
specifics we'd like confirmed:

* Is the summary's `iqm_density_compete` computed over **all** games on
  record or over the most recent 50?
* How are `unstable`, `player_stop`, and mid-game `invalid_game_id` /
  read-timeout games weighted — is each recorded as a single data point
  equal to `density` at the time of the last successful `/place`?
* When does a game stop counting toward the IQM (e.g., how are aborted or
  errored games treated)?

**6. Rate limit accounting (`games_today`, `daily_limit`).**
With the daily limit at 50 and `games_today` counting up toward it, we'd
like to confirm: are **dev-mode** games counted against the 50? (Our
observations suggest yes, but the public docs imply the 50 is
compete-only.) Does an errored or aborted game count the same as a
successful one?

**7. Top-5 private evaluation.**
Could you confirm the cut-off date for the public leaderboard and the
mechanics of the private evaluation for the top 5? The landing page says
"Closes April 28, 2026 at 5:00 PM PDT" — is that the final deadline for
games to count, and are there any rules of engagement for the private
round we should plan for now?

Thanks — happy to provide specific log lines or `game_id`s for any of the
above if it speeds up diagnosis.

Best,
Rahul Sha
pathepurshankar.r@northeastern.edu
