"""The public page (``gym_coach.public``): one HTML string, no outside file of any kind.

The one style and one script are inline and allowed by their SHA-256 in the Content-Security-Policy,
so nothing else can run. Text from the model or the visitor is only ever set with ``textContent``.
The server says "closed" by putting ``class="closed"`` on ``<body>``, which needs no script.
"""

from __future__ import annotations

import base64
import hashlib

EXAMPLES = (
    "How long should I rest between sets for muscle growth?",
    "Does training to failure build more muscle than stopping a few reps short?",
    "What did I lift on the incline dumbbell bench press on 1 April 2024?",
    "How many calories should I eat to lose fat?",
)

_STYLE = """
:root { color-scheme: light dark; --bg: #f7f6f2; --card: #ffffff; --ink: #1d1f1c; --soft: #565a52;
  --line: #d5d3ca; --accent: #1f5c46; --on-accent: #ffffff; --warn: #8a4b08; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #151714; --card: #1f221e; --ink: #eceae3; --soft: #b0b3a9; --line: #3d423a;
    --accent: #8fd3b4; --on-accent: #10261d; --warn: #f0b56b; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 1.0625rem/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 42rem; margin: 0 auto; padding: 2rem 1.125rem 3rem; }
h1 { margin: 0 0 .5rem; font-size: 2rem; line-height: 1.2; }
h2 { margin: 0 0 .5rem; font-size: 1.125rem; }
p { margin: 0 0 .75rem; overflow-wrap: anywhere; }
a { color: var(--accent); }
.soft, footer { color: var(--soft); font-size: .9375rem; }
form { margin: 1.5rem 0 1rem; }
label, legend { display: block; margin-bottom: .375rem; padding: 0; font-weight: 600; }
textarea { display: block; width: 100%; padding: .75rem; border: 1px solid var(--soft);
  border-radius: .5rem; background: var(--card); color: var(--ink); font: inherit; resize: vertical; }
button { font: inherit; border-radius: .5rem; cursor: pointer; }
#ask { margin-top: .75rem; min-height: 2.75rem; padding: .5rem 1.5rem; border: 0;
  background: var(--accent); color: var(--on-accent); font-weight: 600; }
fieldset { margin: 1.5rem 0; padding: 0; border: 0; min-width: 0; }
fieldset button { display: block; width: 100%; margin-top: .5rem; padding: .625rem .75rem;
  border: 1px solid var(--line); background: var(--card); color: var(--ink); text-align: left; }
fieldset button:hover { border-color: var(--accent); }
[aria-disabled="true"] { opacity: .55; cursor: default; }
:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
#shut, #out { margin: 1.5rem 0; padding: 1rem 1.125rem; border: 1px solid var(--line);
  border-left: .25rem solid var(--accent); border-radius: .5rem; background: var(--card); }
#out:empty, #shut { display: none; }
#out.refused, #out.limit, #out.closed, #out.error, #shut { border-left-color: var(--warn); }
#out ul { margin: 0; padding: 0; list-style: none; }
#out li + li { margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--line); }
#out li p { margin: 0; }
#out .cite { display: block; margin-top: .25rem; font-size: .875rem; color: var(--soft);
  overflow-wrap: anywhere; }
#out p:last-child, #shut p:last-child { margin-bottom: 0; }
.closed #shut { display: block; }
.closed form, .closed fieldset { display: none; }
footer { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid var(--line); }
footer p { margin-bottom: .375rem; }
"""

_SCRIPT = """
"use strict";
(function () {
  var form = document.getElementById("form");
  var box = document.getElementById("question");
  var out = document.getElementById("out");
  var controls = document.querySelectorAll("button");
  var busy = false;

  function add(parent, tag, text, cls) {
    var el = document.createElement(tag);
    if (text) { el.textContent = text; }
    if (cls) { el.className = cls; }
    parent.appendChild(el);
    return el;
  }

  function show(state, title, lines) {
    out.className = state;
    out.textContent = "";
    add(out, "h2", title);
    lines.forEach(function (line) { add(out, "p", line); });
  }

  function setBusy(on) {
    busy = on;
    out.setAttribute("aria-busy", String(on));
    controls.forEach(function (b) { b.setAttribute("aria-disabled", String(on)); });
  }

  function showAnswer(reply) {
    show("answer", "Answer", []);
    var list = add(out, "ul");
    reply.answer.forEach(function (part) {
      var item = add(list, "li");
      add(item, "p", part.sentence);
      part.citations.forEach(function (c) {
        var cite = add(item, "span", "Source: ", "cite");
        if (c.link && c.link.indexOf("https://doi.org/10.") === 0) {
          var a = add(cite, "a", c.text);
          a.href = c.link;
          a.rel = "noopener noreferrer";
          a.target = "_blank";
        } else {
          add(cite, "span", c.text);
        }
      });
    });
  }

  function showReply(status, reply) {
    var state = reply && reply.state;
    if (state === "answer") {
      showAnswer(reply);
    } else if (state === "refused") {
      show("refused", "No answer", reply.answer.map(function (part) { return part.sentence; })
        .concat("This is a refusal, not a fault. The coach only answers when its papers or the " +
          "ten sample sessions support every sentence."));
    } else if (state === "limit") {
      show("limit", "Limit reached", [reply.message]);
    } else if (state === "closed" || status === 403) {
      show("closed", "Closed for now", ["The coach is not taking questions at the moment."]);
    } else if (status === 429) {
      show("limit", "Busy", ["Too many questions at once. Wait a few seconds and try again."]);
    } else {
      show("error", "Something went wrong",
        [(reply && reply.state === "error" && reply.message) || "Please try again in a minute."]);
    }
  }

  function send() {
    var question = box.value.trim();
    if (busy) { return; }
    if (!question) {
      show("error", "No question yet", ["Type a question first."]);
      box.focus();
      return;
    }
    show("loading", "Looking for evidence", ["This usually takes a few seconds."]);
    setBusy(true);
    out.scrollIntoView({ block: "nearest" });
    var stop = new AbortController();
    var timer = setTimeout(function () { stop.abort(); }, 35000);
    fetch("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question: question }),
      signal: stop.signal
    }).then(function (resp) {
      return resp.json().catch(function () { return null; }).then(function (reply) {
        showReply(resp.status, reply);
      });
    }).catch(function () {
      show("error", "Something went wrong", ["The coach did not reply. Please try again in a minute."]);
    }).then(function () {
      clearTimeout(timer);
      setBusy(false);
      out.scrollIntoView({ block: "nearest" });
    });
  }

  form.addEventListener("submit", function (event) { event.preventDefault(); send(); });
  box.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      send();
    }
  });
  document.querySelectorAll("fieldset button").forEach(function (b) {
    b.addEventListener("click", function () {
      if (!busy) { box.value = b.textContent; send(); }
    });
  });
})();
"""

_BUTTONS = "\n".join(f'<button type="button">{q}</button>' for q in EXAMPLES)

PAGE = f"""<!doctype html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Gym coach</title>
<link rel="icon" href="data:,">
<style>{_STYLE}</style>
</head>
<body>
<main>
<h1>Gym coach</h1>
<p>Ask about strength training. Answers come only from 25 open-access sports-science papers and ten \
sample sessions from Samrath's training log, and every sentence cites its source. With no evidence, \
the coach refuses to answer.</p>
<p class="soft">Samrath's full log is private. You can ask about the sample sessions as if they were \
your own. <a href="https://github.com/samrathsingh302/gym-coach-agent">See how it works on GitHub</a>.</p>
<section id="shut"><h2>Closed for now</h2><p>The coach is not taking questions at the moment.</p></section>
<noscript><p>Asking a question needs JavaScript turned on.</p></noscript>
<form id="form">
<label for="question">Your question</label>
<textarea id="question" name="question" rows="3" maxlength="300" required></textarea>
<button type="submit" id="ask">Ask</button>
</form>
<section id="out" aria-live="polite" aria-label="Reply"></section>
<fieldset>
<legend>Or try one of these</legend>
{_BUTTONS}
</fieldset>
<footer>
<p>Questions are limited per visitor and are not saved. This is not medical advice.</p>
<p>The papers are shared under Creative Commons Attribution licences. Each source links to its paper.</p>
</footer>
</main>
<script>{_SCRIPT}</script>
</body>
</html>
"""

CLOSED_PAGE = PAGE.replace("<body>", '<body class="closed">')


def _hash(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode() + "'"


CSP = (
    f"default-src 'none'; script-src {_hash(_SCRIPT)}; style-src {_hash(_STYLE)}; img-src data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
