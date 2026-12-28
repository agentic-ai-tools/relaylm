# Set up OpenCode with RelayLM (free cloud models)

This guide connects OpenCode to the RelayLM router. Simple prompts run on
your local model. Complex ones go to a **free** model on
[OpenRouter](https://openrouter.ai), so testing costs nothing.

```text
OpenCode ──► RelayLM router (127.0.0.1:4000) ──► local model         (simple prompts)
                                             └─► OpenRouter free     (complex prompts)
```

> **Why not OpenCode Zen's free models?** They are free only inside the
> OpenCode app. Called through the API from another tool such as the RelayLM
> router, Zen answers `429 FreeUsageLimitError: Free usage limit reached`.
> Zen's paid models work like any other OpenAI-compatible provider.

## Before you start

- RelayLM is installed, and Docker or Podman works.
- OpenCode is installed (`opencode --version`). Tested with v2.4.5.
- You have an NVIDIA GPU, or you accept that the local model may not fit.

## 1. Get a free OpenRouter API key

1. Sign in at <https://openrouter.ai> and create an API key under **Keys**.
2. Pick a free model, one whose id ends in `:free`. List the current ones
   that support tool calls, which coding agents need:

   ```bash
   curl -s https://openrouter.ai/api/v1/models | python3 -c "import sys,json; [print(m['id']) for m in json.load(sys.stdin)['data'] if m['id'].endswith(':free') and 'tools' in (m.get('supported_parameters') or [])]"
   ```

   This guide uses `google/gemma-4-31b-it:free`. Free models change over
   time, so use one from the list.

Free models are rate-limited, to about 50 requests a day on an account that
has never bought credits. That is enough to test, not to work all day.

## 2. Start RelayLM

```bash
relaylm setup
```

When it finishes, it prints three things you need:

```text
Setup complete! Router ready at http://127.0.0.1:4000/v1
Use model 'relaylm-auto' for automatic routing ...
API key for the router: sk-...
```

Copy the router API key. Run `relaylm setup` again at any time to see it
again.

## 3. Add OpenRouter as the cloud provider

OpenRouter speaks the OpenAI API, so add it as the `openai` provider with
OpenRouter's base URL:

```bash
relaylm providers add openai \
  --base-url https://openrouter.ai/api/v1 \
  --model google/gemma-4-31b-it:free
```

Paste your OpenRouter API key when prompted.

The router restarts with the new provider. Expect `Router updated at
http://127.0.0.1:4000/v1`.

Inside the router this provider is named `openai`, even though it is
OpenRouter.

## 4. Check the router routes correctly

Send one simple and one complex prompt. Replace `$KEY` with the router API
key from step 2. Use the router key here, not the OpenRouter key.

```bash
KEY=sk-...

# Simple: should stay local
curl -si http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"relaylm-auto","messages":[{"role":"user","content":"Reply with the word hello."}]}' \
  | grep -iE '^x-litellm-(model-name|complexity-router-tier)|"error"'

# Complex: should go to OpenRouter
curl -si http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model":"relaylm-auto","messages":[{"role":"user","content":"Refactor a Python class to use dependency injection. Keep it short."}]}' \
  | grep -iE '^x-litellm-(model-name|complexity-router-tier)|"error"'
```

The router reports its decision in response headers:

| | `x-litellm-complexity-router-tier` | `x-litellm-model-name` |
|---|---|---|
| Simple prompt | `SIMPLE` or `MEDIUM` | `hosted_vllm/<your local model>` |
| Complex prompt | The lowest tier that goes to the cloud: `MEDIUM` with a small local model, `COMPLEX` or `REASONING` with a larger one | `openai/google/gemma-4-31b-it:free` |

The response body's `model` field always says `relaylm-auto`, so do not use
it to tell where a prompt went. If you get a line with `"error"` instead,
the router chose a backend, but that backend refused. The message says why;
see Troubleshooting.

## 5. Point OpenCode at the router

`relaylm setup` already did this. It added a `relaylm` provider to your
OpenCode config: `~/.config/opencode/opencode.json` (or `opencode.jsonc`)
on Linux and macOS, `%USERPROFILE%\.config\opencode\` on Windows. It
printed `OpenCode: added provider relaylm (<path>)`. Your default model is
unchanged. To make RelayLM the default, run:

```bash
relaylm autoconfig --set-default
```

If your config file has comments, setup leaves it alone, because
rewriting it would delete them. It prints the block to add instead. Add it
by hand; it looks like this:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "relaylm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "RelayLM",
      "options": {
        "baseURL": "http://127.0.0.1:4000/v1",
        "apiKey": "sk-... (router API key from step 2)"
      },
      "models": {
        "relaylm-auto": { "name": "RelayLM auto" }
      }
    }
  },
  "model": "relaylm/relaylm-auto"
}
```

Check that OpenCode sees it:

```bash
opencode models | grep relaylm
# relaylm/relaylm-auto
```

## 6. Try it

Run each command from a scratch folder. OpenCode may edit files in the
current folder.

```bash
opencode run "Reply with the word hello."
opencode run "Investigate why a Python dict lookup raises KeyError and explain the root cause."
```

To see which backend answered, watch the router log in a second terminal:

```bash
docker logs -f $(docker ps -q --filter label=relaylm.managed=router)
```

## Change what counts as complex

Prompts that contain words such as `refactor`, `migrate`, `root cause` or
`investigate` go to the cloud. To change the list, see
[Routing Keywords](config.md#routing-keywords).

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `401` from the router | OpenCode or curl is not sending the router API key. Use the key `relaylm setup` printed, not the OpenRouter key. |
| `429` on complex prompts | The free model's rate limit is used up for today, or the model is busy. Wait, or pick another `:free` model and run step 3 again. |
| `FreeUsageLimitError` | You are using an OpenCode Zen free model, which only works inside the OpenCode app. Use OpenRouter as in step 3. |
| Complex prompt stays local | The prompt has no complex keyword, and the scorer rated it a tier your local model serves (setup prints the split). Add a keyword to `routing.complex_keywords`, or set `routing.local_tiers`; see [Local Tiers](config.md#local-tiers). |
| Simple prompt fails with a context-length error | OpenCode's system prompt plus tools is larger than the local model's context. Use a model with a longer context, or pin `relaylm/openai` for this work. |
| A free model disappears | Free models rotate. Pick another from step 1 and run step 3 again. |
