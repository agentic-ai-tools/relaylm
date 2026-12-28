# Set up Claude Code with RelayLM and Anthropic

This guide connects Claude Code to the RelayLM router. Simple prompts run on
your local model. Complex ones go to Claude through the Anthropic API.

```text
Claude Code ──► RelayLM router (127.0.0.1:4000) ──► local model       (simple prompts)
                                                └─► Anthropic API     (complex prompts)
```

## Pro or Max subscription vs. API key

The cloud side needs an **Anthropic API key** with pay-as-you-go billing.
A Claude Pro or Max subscription cannot be used here:

- The router calls Anthropic for you, and it can only do that with an API key.
- Anthropic's terms allow subscription logins only in Claude Code and
  Claude.ai themselves. They do not allow routing them through other tools.

Once Claude Code points at RelayLM, it sends the router key, not your
subscription login. Your subscription stays untouched, and RelayLM traffic
does not count against its limits.

To test without paying, use a free cloud model instead. Follow steps 1 and
3 of [the OpenCode guide](setup-opencode.md#1-get-a-free-openrouter-api-key)
and skip step 2 below. Claude Code works with that setup too.

## Before you start

- RelayLM is installed, and Docker or Podman works.
- Claude Code is installed (`claude --version`).
- You have an API key from <https://console.anthropic.com> with billing set up.

## 1. Start RelayLM

```bash
relaylm setup
```

Copy the router API key it prints (`API key for the router: sk-...`). Run
`relaylm setup` again at any time to see it again.

## 2. Add Anthropic as the cloud provider

```bash
relaylm providers add anthropic
```

Paste the key when prompted.

Complex prompts go to `claude-sonnet-5-5`. To pick another model, add for
example `--model claude-opus-5-5`. The router restarts with the new
provider.

## 3. Check the router routes correctly

The router speaks the Anthropic Messages API, the same one Claude Code uses.
Replace `$KEY` with the router API key.

```bash
KEY=sk-...

# Simple: should stay local
curl -si http://127.0.0.1:4000/v1/messages \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"relaylm-auto","max_tokens":50,"messages":[{"role":"user","content":"Reply with the word hello."}]}' \
  | grep -iE '^x-litellm-(model-name|complexity-router-tier)|"error"'

# Complex: should go to Claude
curl -si http://127.0.0.1:4000/v1/messages \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{"model":"relaylm-auto","max_tokens":200,"messages":[{"role":"user","content":"Refactor a Python class to use dependency injection. Keep it short."}]}' \
  | grep -iE '^x-litellm-(model-name|complexity-router-tier)|"error"'
```

The router reports its decision in response headers:

| | `x-litellm-complexity-router-tier` | `x-litellm-model-name` |
|---|---|---|
| Simple prompt | `SIMPLE` or `MEDIUM` | `hosted_vllm/<your local model>` |
| Complex prompt | The lowest tier that goes to the cloud: `MEDIUM` with a small local model, `COMPLEX` or `REASONING` with a larger one | `anthropic/claude-sonnet-5-5` |

The response body's `model` field always says `relaylm-auto`, so do not use
it to tell where a prompt went. A line with `"error"` means the router chose
a backend, but that backend refused. The message says why.

## 4. Point Claude Code at the router

```bash
relaylm autoconfig --claude-code
```

This adds the settings below to your **user** settings file,
`~/.claude/settings.json` (`%USERPROFILE%\.claude\settings.json` on
Windows), after backing it up. Your other settings stay as they are. It is
not done by `relaylm setup`, because while these settings are in place
every Claude Code session goes through the router.

If your settings file has comments, RelayLM leaves it alone and prints the
block to add by hand. Never put these settings in a project's
`.claude/settings.json`, which gets committed.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:4000",
    "ANTHROPIC_AUTH_TOKEN": "sk-... (router API key from step 1)",
    "ANTHROPIC_MODEL": "relaylm-auto",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "relaylm-auto",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "relaylm-auto",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "relaylm-auto",
    "CLAUDE_CODE_SUBAGENT_MODEL": "relaylm-auto"
  }
}
```

What each setting does:

- `ANTHROPIC_BASE_URL` is the router URL, **without** `/v1`.
- `ANTHROPIC_AUTH_TOKEN` is the router key, not your Anthropic key.
- The model settings send every request to `relaylm-auto`. That includes
  background tasks (the "haiku" model) and subagents, which would otherwise
  ask for model names the router does not serve.

## 5. Try it

Start Claude Code and run `/status`. It should show the RelayLM base URL
and the auth token as the active credential. Then try:

```text
Reply with the word hello.
Investigate why a Python dict lookup raises KeyError and explain the root cause.
```

To see which backend answered, watch the router log in a second terminal:

```bash
docker logs -f $(docker ps -q --filter label=relaylm.managed=router)
```

To go back to normal Claude Code, run `relaylm autoconfig revert`, or remove the `env` entries above.

## Change what counts as complex

Prompts that contain words such as `refactor`, `migrate`, `root cause` or
`investigate` go to the cloud. To change the list, see
[Routing Keywords](config.md#routing-keywords).

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `401` | Claude Code is not sending the router key. Check `ANTHROPIC_AUTH_TOKEN`, then `/status`. |
| Warning about two credential sources | You are also logged in with a subscription. That is fine, because the token wins. To silence the warning, run `/logout`. |
| `Unexpected value(s)` or `Extra inputs are not permitted` | Add `"CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1"` to `env`. |
| Simple prompts fail with a context-length error | Claude Code's system prompt and tools take many tokens and may not fit the local model's context. Use a model with a longer context, or set `ANTHROPIC_MODEL` to `anthropic` to send everything to Claude. |
| Complex prompt stays local | The prompt has no complex keyword, and the scorer rated it a tier your local model serves (setup prints the split). Add a keyword to `routing.complex_keywords`, or set `routing.local_tiers`; see [Local Tiers](config.md#local-tiers). |
