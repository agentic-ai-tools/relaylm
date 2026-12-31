---
type: "Reference"
title: "RelayLM threat model: router to started endpoints"
description: "Threat model for the path FS-010 adds: the LiteLLM router container reaching model servers that RelayLM started, including Colibrì, which has no authentication, on the relaylm container network's gateway address, and the endpoints.json registry that decides where prompts go."
tags: [relaylm, security]
x-relaylm-artifact: threat-model
---

This first model covers only the trust boundary that FS-010 adds. The rest of RelayLM (cloud provider keys, the router's master key, agent configuration, the Bedrock forwarder) is not modelled here yet. Scores are after the listed controls.

## Scope

RelayLM's FS-010 release covers:

- The LiteLLM router container sending prompts to local model servers: setup's vLLM or llama.cpp container, and a Colibrì host process started by `relaylm fit --start`.
- The `endpoints.json` registry that chooses those servers.
- `relaylm stop`.
- Colibrì as a native Windows process, reached from the router container (FS-011).
- Process mode on Windows: llama.cpp and LiteLLM as processes of the user, downloaded by RelayLM (FS-011).
- The sandbox on Windows: an untrusted program in an MXC container, and the gate it reaches RelayLM through (FS-011).

Out of scope:

- Cloud providers and their keys.
- The router's own API key.
- Team mode's LAN-facing router port.
- The contents of models.

## Assets

- Prompts and replies in flight: often source code, sometimes secrets pasted by the user.
- The endpoint registry (`~/.config/relaylm/endpoints.json`), which decides where prompts go.
- Local compute (CPU, RAM, NVMe bandwidth, GPU) that Colibrì uses.
- Processes on the host that `relaylm stop` could end.

## Data flow and trust boundaries

```mermaid
flowchart LR
  subgraph user[Developer machine, user account]
    agent[Coding agent]
    cli[relaylm CLI]
    registry[(endpoints.json)]
    gate[Sandbox gate]
    coli[Colibri coli serve, gateway:8001]
  end
  subgraph box[MXC container, untrusted]
    program[Program in the sandbox]
  end
  subgraph net[relaylm container network]
    router[LiteLLM router container]
    vllm[vLLM or llama.cpp container]
    other[Other containers on the network]
  end
  subgraph cloud[External]
    provider[Cloud provider]
    hub[Hugging Face]
  end
  cli --> registry
  cli --> router
  cli -.-> hub
  agent -.-> router
  router -.-> vllm
  router -.-> coli
  router -.-> provider
  other -.-> coli
  program -.-> gate
  gate -.-> router
```

## STRIDE

| ID | Component or boundary | Category | Threat | L | I | Risk | Control | Owner | Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S-1 | Router to Colibrì | Spoofing | After Colibrì dies, another local program listens on gateway:8001, and the router sends it prompts | 1 | 4 | 4 Low | Each router build checks that the server lists the registered model id and that the pid is still `coli serve`; the gateway address is reachable only from this host | relaylm maintainers | `test_live_keeps_answering_coli_and_drops_the_rest` |
| T-1 | endpoints.json | Tampering | A process running as the user rewrites `router_url` so prompts go to a server it controls | 1 | 4 | 4 Low | The file is in the user's config directory with the user's permissions, like `config.yml` and the keychain fallback; a process with that access already owns the account | relaylm maintainers | `test_malformed_registry_reads_empty` |
| I-1 | Colibrì bind address | Information disclosure | Colibrì is bound to a LAN interface and other machines can use the model without a key | 1 | 3 | 3 Low | Binds only the gateway that `network inspect` reports for the `relaylm` network, after checking that it is a private address this host can bind; otherwise binds `127.0.0.1` | relaylm maintainers | `test_no_usable_gateway_keeps_loopback` |
| I-2 | Router to cloud | Information disclosure | When the local server dies, `relaylm-auto` sends prompts meant for the local model to the cloud provider | 3 | 2 | 6 Medium | Accepted: the user configured that provider for `relaylm-auto`, which already sends hard prompts there; `local` never falls back (FS-010.3.9). `setup --local-only` takes the cloud out of `relaylm-auto` altogether (FS-013.3.44) | relaylm maintainers | `test_auto_falls_back_to_the_cloud_on_any_error`, `test_auto_has_no_way_to_the_cloud` |
| D-1 | Other containers to Colibrì | Denial of service | Another container on the `relaylm` network, or a local program, floods Colibrì, which has no key | 2 | 2 | 4 Low | Accepted: only RelayLM's own containers join that network, and local programs can already reach any local port | relaylm maintainers | |
| E-1 | relaylm stop | Elevation of privilege | `stop` ends an unrelated process whose pid was recycled from Colibrì | 1 | 3 | 3 Low | `colibri.pid` is trusted only while `/proc/<pid>/cmdline` names `coli serve` (FS-006.3.6); the stop runs as the user | relaylm maintainers | `test_stop_ignores_a_pid_that_is_not_coli` |
| I-3 | Colibrì on Windows | Information disclosure | A container outside the `relaylm` network reaches Colibrì on `127.0.0.1` through `host.docker.internal` and uses the model, which has no key | 2 | 2 | 4 Low | Listens on loopback only, so other machines cannot; Colibrì refuses every `Host` name but its own and the one RelayLM passes with `--allowed-host`, which stops web pages (DNS rebinding) but not a container; accepted for containers, which the user starts | relaylm maintainers | `test_windows_router_url_is_asked_from_the_container` |
| E-2 | relaylm stop on Windows | Elevation of privilege | `stop` ends an unrelated process, and all it started, whose pid was recycled from Colibrì | 1 | 3 | 3 Low | The pid counts only with the creation time recorded at the start | relaylm maintainers | `test_stop_ignores_a_pid_that_is_not_coli`, `test_a_recycled_pid_is_not_ours_on_windows` |
| E-3 | Starting `coli` on Windows | Elevation of privilege | A model path with `&` or `%` runs a command through `cmd.exe` | 1 | 4 | 4 Low | RelayLM runs the `coli` script with its own Python and an argument list, never `coli.cmd` | relaylm maintainers | `test_odd_model_path_arrives_unchanged` |
| T-2 | llama.cpp download | Tampering | A changed release archive or a broken connection makes RelayLM run another program as the user | 1 | 5 | 5 Low | HTTPS; each archive's SHA-256 is fixed in the source and checked before unpacking; paths that leave the folder are refused; a failed check installs nothing | relaylm maintainers | `test_a_bad_archive_installs_nothing` |
| T-3 | LiteLLM from PyPI | Tampering | A malicious release of a LiteLLM dependency runs as the user, with the provider keys in its environment; no container holds it | 1 | 5 | 5 Low | LiteLLM's own version is pinned; its environment is separate from RelayLM's; its dependencies resolve at install time, accepted as with `--native` on Linux; container mode stays available | relaylm maintainers | |
| I-4 | Process mode servers | Information disclosure | llama.cpp, which has no key, or the router is reachable from other machines | 1 | 3 | 3 Low | Both get `--host 127.0.0.1`, and variables of the user's shell that could change it do not reach them | relaylm maintainers | `test_llamacpp_listens_on_loopback_and_needs_its_gpu`, `test_a_server_gets_a_clean_environment` |
| I-5 | Process mode environment | Information disclosure | Keys of the user's shell or of a project's `.env` reach a server and its logs | 2 | 3 | 6 Medium | Servers get a fixed list of variables, and run in the config directory, where LiteLLM finds no project `.env`; keys are never in arguments | relaylm maintainers | `test_a_server_gets_a_clean_environment` |
| S-2 | Process mode ports | Spoofing | Another program already listens on the model or router port, and RelayLM takes it for its server | 2 | 3 | 6 Medium | The port must be free, or held by our recorded process, before a start | relaylm maintainers | `test_a_port_another_program_holds` |
| T-4 | Sandbox to the project's Git folder | Tampering | A sandboxed program plants a hook, a setting or a `commondir` file, and Git runs it outside later | 1 | 5 | 5 Low | What makes Git run programs is read-only, also before it exists; `.git` is held open so that it cannot be swapped; a new `.git` is reported | relaylm maintainers | `test_escapes_fail_and_work_goes_on`, `test_a_git_folder_is_locked` |
| T-5 | Sandbox, next run | Tampering | A program leaves a link or a forged `pyvenv.cfg` or `.git` file, so that the next run opens another folder to it | 1 | 4 | 4 Low | Links out of the project are not followed; a worktree must point back; a Python folder must hold Python; the container cannot make links | relaylm maintainers | `test_what_a_program_left_behind_opens_nothing_next_time`, `test_a_worktree_adds_the_shared_folder_only_if_it_points_back` |
| T-6 | MXC launcher download | Tampering | A changed launcher runs as the user and contains nothing | 1 | 5 | 5 Low | SHA-256 fixed in the source; without support for the policy nothing is started | relaylm maintainers | `test_a_changed_launcher_is_not_used`, `test_no_support_starts_nothing` |
| T-7 | Colibrì download on Windows | Tampering | A changed release archive or a broken connection makes RelayLM run another program as the user | 1 | 5 | 5 Low | HTTPS; each archive's SHA-256 is fixed in the source and checked before unpacking; paths that leave the folder are refused; a failed check installs nothing; the server listens on loopback only (I-3) | relaylm maintainers | `test_a_bad_archive_installs_nothing`, `test_setup_installs_the_release_that_fits_the_gpu` |
| T-8 | GGUF files of `unsloth` | Tampering | `unsloth`, who converts models of others, or someone with its Hugging Face account, publishes a file that exploits llama.cpp's parser or holds a changed model (FS-013) | 1 | 4 | 4 Low | `setup` and `fit` never pick these two models by themselves; llama.cpp gets no secrets and listens on loopback, in a container where there is one. The files' SHA-256 and commit are fixed in the source; `relaylm optimize`, and `setup` with its result, check a file before llama.cpp loads it by its path. What `setup --models` names, llama.cpp downloads itself over HTTPS, without that check | relaylm maintainers | `test_the_30b_moe_models_are_never_picked`, `test_every_file_has_its_own_hash_and_a_commit`, `test_a_download_that_differs_is_refused`, `test_a_checked_file_is_passed_by_path` |
| T-9 | Models found on Hugging Face | Tampering | A stranger's model, repackaged by one of the seven publishers of `ami/hub.py`, exploits llama.cpp's parser, or its details mislead RelayLM or the terminal (FS-013) | 1 | 4 | 4 Low | Only those publishers' files; names, commit and SHA-256 are checked against patterns and shown texts are cleaned; the header is read with a size limit; the user sees maker, publisher and license before a download, which is fixed to the commit and checked against the SHA-256 the Hub stated; llama.cpp gets no secrets and listens on loopback, in a container where there is one | relaylm maintainers | `test_reasons_to_leave_a_model_out`, `test_no_usable_file_no_candidate`, `test_nonsense_answers_never_break_the_command`, `test_a_download_that_differs_is_refused` |
| I-10 | The search on Hugging Face | Information disclosure | The request tells the Hub, which sees the IP address, what the user works on (FS-013) | 2 | 1 | 2 Low | It holds only fixed tags and publishers, never the token, the hardware or a prompt; the guide says so; `setup` without a workload never searches | relaylm maintainers | `test_every_workload_asks_each_publisher_for_its_tags`, `test_a_found_model_has_what_the_sizing_needs` |
| I-9 | Test servers of `relaylm optimize` | Information disclosure | While it tests, another program reaches the test server, or prompts reach a cloud provider because the local server is away (FS-013) | 2 | 2 | 4 Low | Test servers listen on loopback only, on a random port, without the router's network name, and get no user data; the question before the start says where prompts go, and local-only keeps them here | relaylm maintainers | `test_test_servers_stay_out_of_reach`, `test_private_workloads_keep_prompts_here` |
| I-8 | Local-only routing | Information disclosure | With local-only on, private prompts still reach a cloud provider: an agent asks for a cloud model by its name, or an older RelayLM that does not know the setting rebuilds the router | 2 | 3 | 6 Medium | Accepted: a name is the user's own choice, and the output and the guide say both; any value but `false` keeps it on; it is saved before a router is built | relaylm maintainers | `test_auto_has_no_way_to_the_cloud`, `test_local_only_is_saved_before_the_router_and_stays` |
| E-5 | Model cache repair | Elevation of privilege | The container that gives a root-owned cache back runs as root on the user's files, and a link planted in the cache makes it change a file elsewhere (FS-012) | 1 | 4 | 4 Low | One fixed `chown` in the pinned server image, with no network and only the cache mounted; it changes links themselves and only root's entries; it runs only for a user who already controls Docker; the model servers themselves no longer run as root there | relaylm maintainers | `test_a_root_owned_cache_is_given_back_first` |
| I-6 | Sandbox to the network | Information disclosure | A program sends the project's code away, or reaches the LAN and other local servers | 2 | 4 | 8 Medium | No network in the container; the gate opens port 443 of listed names only, at an address checked to be public. Accepted: some listed hosts take uploads; the user edits the list | relaylm maintainers | `test_refused_hosts`, `test_escapes_fail_and_work_goes_on` |
| I-7 | Sandbox to the router | Information disclosure | A model call names a URL that the router, a provider or the model server fetches from outside, past the allow list | 2 | 4 | 8 Medium | The gate refuses calls with such fields and writes each request anew. Accepted: a cloud provider's own web tools | relaylm maintainers | `test_urls_that_others_would_fetch` |
| E-4 | Sandbox to the router | Elevation of privilege | A program uses the router's administration or its key | 1 | 4 | 4 Low | A fixed list of paths; one request per connection; the gate adds the key, which never enters the container | relaylm maintainers | `test_nothing_but_model_calls_reaches_the_router`, `test_a_request_cannot_smuggle_another` |
| S-3 | The gate's pipe | Spoofing | Another local program uses the gate, and so the router's key | 1 | 3 | 3 Low | Random name, first-instance flag, access for this user and app containers on this machine only, and a token per launch | relaylm maintainers | |
| D-2 | Sandbox | Denial of service | A program uses all memory, or leaves processes behind | 2 | 2 | 4 Low | A job object limits memory and processes, and ends all when RelayLM ends. Accepted: it can fill the disk | relaylm maintainers | `test_killing_relaylm_ends_the_program` |
| R-1 | Router build | Repudiation | Nobody can tell which server answered a prompt after a dead endpoint was dropped | 2 | 1 | 2 Low | Accepted: each build prints the endpoints it dropped; the router logs the model name of each call | relaylm maintainers | |

## STRIDE-AI

| ID | Component | Layer | Category or added row | Threat | L | I | Risk | Control | OWASP LLM | Test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AI-1 | LiteLLM router | Infrastructure | Model Impersonation | A server poses as the registered local model and answers prompts with its own output | 1 | 4 | 4 Low | Live check of model id and pid at each build (S-1); registry writable only by the user (T-1) | LLM03 | `test_restart_keeps_a_running_colibri` |
| AI-2 | Colibrì | Infrastructure | Resource Exhaustion | Unauthenticated requests from other local containers keep Colibrì busy, so agent prompts wait | 2 | 2 | 4 Low | Accepted: local-only reach (I-1); `relaylm stop colibri` ends it | LLM10 | |
| AI-3 | LiteLLM router | Application | Provenance Loss | A reply cannot be traced to the server that produced it once endpoints change | 2 | 1 | 2 Low | Accepted: each non-primary endpoint keeps its own model name in the router config; builds print dropped endpoints | LLM09 | `test_other_endpoints_reachable_by_name` |
| AI-4 | Models found on Hugging Face | Model | Model and prompt supply chain | A repackaged model was trained to give harmful answers or tool calls, or has no safeguards, and an agent acts on them (FS-013) | 1 | 4 | 4 Low | Only seven publishers, merges left out, the maker shown before a download; models marked uncensored only for `red-teaming`, each with its own yes and never by `--yes`. What a model learned cannot be checked: the coding agent's own permission questions remain the last control | LLM03 | `test_uncensored_models_only_for_red_teaming_and_labeled`, `test_uncensored_is_confirmed_by_itself_and_never_by_yes` |

## Attack chains

| Chain | Steps (threat IDs) | End state | L | I | Risk | Breaking controls and their layers | Detection | Scenario test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-1 | T-1, AI-1 | Prompts with source code go to a server an attacker runs | 1 | 4 | 4 Low | Registry under user-only permissions (Infrastructure); model id and pid check before each build (Application) | Build output names dropped or replaced endpoints | `test_dead_endpoint_is_dropped_at_the_next_build` |
| C-2 | S-1, AI-1 | A local program takes over port 8001 after Colibrì dies and answers agent prompts | 1 | 4 | 4 Low | Model id and pid check (Application); gateway address unreachable from other machines (Infrastructure) | Build output names the dropped endpoint | `test_restart_keeps_a_running_colibri` |
| C-3 | T-4, I-6 | An agent misled by text it read runs code outside the sandbox through Git, and sends source code away | 1 | 5 | 5 Low | Read-only Git files (Infrastructure); allow list in the gate (Edge) | A new `.git` and refused hosts are named at the end; `sandbox.log` | `test_escapes_fail_and_work_goes_on` |

## Residual risk

| ID | Risk | Register entry |
| --- | --- | --- |

## Review

- 2026-12-30: the search for models on Hugging Face (FS-013): T-9, I-10 and AI-4.
- 2026-12-30: `relaylm optimize` (FS-013): I-9, and T-8 now that RelayLM checks the files.
- 2026-12-30: added local-only routing (FS-013): I-8, and a control for I-2.
- 2026-12-30: added GGUF files of a publisher other than the model's maker (FS-013): T-8.
- 2026-12-26: added Colibrì on native Windows (FS-011): I-3, E-2 and E-3.
- 2026-12-26: added the sandbox on Windows (FS-011): T-4, T-5, T-6, I-6, I-7, E-4, S-3, D-2 and C-3.
- 2026-12-26: added process mode on Windows (FS-011): T-2, T-3, I-4, I-5 and S-2.
- 2026-12-20: first model, scoped to FS-010. Not yet reviewed by a second person; pull request to follow.
- 2026-12-28: `relaylm setup` installs Colibrì on Windows (FS-011.3.29): T-7.
