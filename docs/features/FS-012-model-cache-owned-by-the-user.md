---
type: Capability
title: "Model cache owned by the user"
description: "Runs the vLLM and llama.cpp containers as the host user where container root is the host's root, and gives a Hugging Face cache that is already root-owned back to the user without sudo, so hf download works next to RelayLM. Adds setup --backend to choose the engine."
tags: [feature-spec]
x-fs-id: FS-012
x-fs-status: draft
x-fs-repo: relaylm
x-fs-requirement: ""
x-fs-parent: ""
x-fs-depends-on: ["FS-006", "FS-011"]
x-fs-deprecates: []
x-fs-created: "2026-12-28"
---

# FS-012 Model cache owned by the user

Original prompt: [FS-012 prompt](prompts/FS-012.md). FS-011 left this problem out of its scope.

## 1. Context

The model server containers run as root and mount `~/.cache/huggingface`. Where container root is the host's root, what they create there belongs to root, and `hf download` then fails with `Permission denied`.

Checked on 2026-12-28 against `main` at `6de32a2`, on Windows 11 with WSL2 Ubuntu, Docker Desktop 4.102 (engine 29.10.1) and an RTX 3060 Ti. The tests used a scratch folder.

| Case | Result |
|---|---|
| The real cache on this machine | `huggingface`, `hub` and `llama.cpp` belong to root; the user cannot write to `hub`. It holds 199 root-owned entries, 38 GB. |
| Root container, folder missing on the host | Docker creates the folder **and its missing parents** as root. On a new machine that includes `~/.cache` itself. |
| **Docker Desktop, used from WSL2** | **Affected**, the same as Docker Engine: files in the distro keep the container's uid. The guide names only Docker Engine. |
| Docker Desktop, used from Windows | Not affected: container root and uid 1000 can both write to a Windows folder. |
| `--user` with the folder missing | Fails: Docker creates it as root, so RelayLM must create it first. |
| `--user` with the mount under `/root` | Fails: `/root` has mode 700 in the images. The mount has to move. |
| `--user` on a cache that is root-owned | Fails with `Permission denied`, so an existing cache must be repaired first. |
| llama.cpp `b13043` with `--user 1000:1000`, cache at `/hf` | Works: downloaded a GGUF, answered a chat with the GPU passed in. Every file belongs to the user. |
| vLLM 0.34.0 with `--user` | CUDA is available, a Hub download to `/hf` belongs to the user, and the API server imports. Serving a model was tested after the build (see the changelog). |
| vLLM's image, uid without an account in it (4321) | `getpass.getuser()` raises `KeyError`. Setting `USER` fixes it. Uid 1000 has an account (`ubuntu`), so a test with 1000 alone hides this. |
| `chown` in a container of the server's own image | **Changes ownership without sudo**, in about 0.4 s for a small folder. With `-hR --from=0` it leaves other users' files and the targets of links alone. Works in both images. |
| An old-style root container on a user-owned cache | Reads and writes it, so going back to an older RelayLM works. |

So changing ownership needs root, but not `sudo`: a user who can run rootful Docker can already do it through a container.

Only the model servers are affected. The router mounts one file, read-only. `--native` and process mode run no container.

## 2. Scope

### In scope

- vLLM and llama.cpp containers started by `setup`, `setup --team` and `fit --start`.
- Docker Engine on Linux and in WSL2, and Docker Desktop used from WSL2.
- Repairing a cache that is already root-owned.
- `relaylm setup --backend`, which overrides the 24 GB rule, so that vLLM can be tested on a smaller GPU.

### Out of scope

- The router container, `--native` and process mode.
- Using the host's `HF_HOME` or `HF_HUB_CACHE` as the containers' cache: they keep using `~/.cache/huggingface`.
- Keeping vLLM's compile cache between containers. It is lost with the container today, and stays so.
- Rootful Podman, and a Docker engine on another machine.

## 3. Requirements

### Which user

- **FS-012.3.1** The container runs with `--user <uid>:<gid>` of the user who runs RelayLM when all of these hold; else its user is not set, as today:

  | Condition | Else, because |
  |---|---|
  | RelayLM runs on Linux, WSL2 included | Windows and macOS share files through a VM that handles ownership |
  | The user is not root | Files are root's either way |
  | The runtime is Docker | Podman run by a user is rootless: container root is already that user |
  | `docker info` lists neither `rootless` nor `userns` in `SecurityOptions` | Container root is not the host's root, and `--user` would map to a uid that is not the user's |
  | Not Docker Desktop on Linux outside WSL2 | Its VM maps ownership to the user |

- **FS-012.3.2** When `docker info` fails, the command stops with that error. It does not guess: a wrong guess changes the signature and restarts a healthy server.

### Paths in the container

- **FS-012.3.3** In every container the cache is mounted at `/hf`, with `HF_HOME=/hf` and, for llama.cpp, `LLAMA_CACHE=/hf/llama.cpp`. The host folder and its layout do not change, so nothing is downloaded again.
- **FS-012.3.4** With `--user`, `HOME=/tmp` and `USER=relaylm` are set as well, since the uid may have no account or home in the image. They are set in the container only: the Docker CLI finds its contexts and credentials through its own `HOME`.
- **FS-012.3.5** Before a container starts, RelayLM creates `~/.cache/huggingface` as the user, so that Docker never creates it or its parents.

### A cache that is already root-owned

- **FS-012.3.6** When FS-012.3.1 sets a user and the cache, or anything in it, belongs to uid 0, RelayLM gives those entries to the user before it starts the server. It runs `chown -hR --from=0 <uid>:<gid>` in a container of the server's own image, already pulled, with no network and only the cache mounted. Entries of other users are not changed. When `~/.cache` itself belongs to root, because Docker created it, that folder is given back too, without its content. It prints one line for each: `Giving <folder> back to your user (it belonged to root)...`
- **FS-012.3.7** This happens after the old model server is removed, so that nothing writes as root meanwhile. When nothing belongs to root, no extra container runs.
- **FS-012.3.8** When the folder cannot be created, or the repair fails, the command stops, names the folder and prints the `sudo chown` line that fixes it.

### Containers that are already running

- **FS-012.3.9** `user=<uid>:<gid>` is part of the signature only when it is set. A server that ran as root on an affected machine is replaced once; signatures on Windows, macOS and Podman do not change, so those servers keep running.
- **FS-012.3.10** The replacement goes through `reconcile` as any other change: it asks, or goes on with `--yes`. The question says why: `The model server runs as root and makes your model cache root-owned.` `fit --start` never replaces setup's server, so there the user runs `relaylm setup` first, as its error says.

### Choosing the engine

- **FS-012.3.12** `relaylm setup --backend vllm` or `--backend llamacpp` uses that model server in place of the 24 GB rule, for that run only. The next setup without it follows the rule again, and asks before it replaces the server. This reverses the decision of `specs/010-cpu-backend` to have no such flag.
- **FS-012.3.13** Setup stops with exit code 2 for any other value, for `llamacpp` with `--team`, and for `vllm` without an NVIDIA GPU or without a container runtime.
- **FS-012.3.14** When vLLM replaces a running llama.cpp, setup picks the model afresh. It otherwise never picks a smaller model than the running one, and a model that fits as a 4-bit GGUF may not fit vLLM. This also applies to `--team`.

### Documentation

- **FS-012.3.11** The guide's troubleshooting entry says that `relaylm setup` repairs the cache, names Docker Desktop in WSL2 as affected, and keeps the `sudo chown` line for a machine without RelayLM's containers.

## 4. Design

- `container/runtime.py`: `host_user(runtime) -> str | None` decides FS-012.3.1, and `run_container` gets a `user` argument.
- `container/vllm.py`: `VLLMManager` asks for the user once and uses it in `_signature` and `start_container`; `ami/backends/vllm.py` uses the same manager, so `fit` and `setup` agree. The repair is called in `start_container`, which `reconcile` calls after removing old containers.
- No new setting or dependency.

## 5. Security and rollback

- The servers lose root in the container, and a bug in vLLM or llama.cpp no longer writes to the cache as the host's root.
- The repair runs one fixed command as root, on one folder, without network. `-h` keeps it from following links out of the cache. The user already has this power through Docker.
- The threat model gets a row for the repair container.
- Rollback: install the older version and run `relaylm setup`. Its root containers use a user-owned cache without changes; new downloads are root's again.

## 6. Acceptance criteria

Automated, with stubs:

- **FS-012.6.1** Verifies FS-012.3.1, FS-012.3.2. Each row of the table, and a failing `docker info`.
- **FS-012.6.2** Verifies FS-012.3.3, FS-012.3.4. The run command for vLLM and llama.cpp, with and without a user.
- **FS-012.6.3** Verifies FS-012.3.5 to FS-012.3.8. The folder is made before the run; the repair runs after the removal and only when something is root's; its failure names the `sudo` line.
- **FS-012.6.4** Verifies FS-012.3.9, FS-012.3.10. The signature recorded in `test_windows.py` still holds without a user, and differs with one.

- **FS-012.6.13** Verifies FS-012.3.12, FS-012.3.13. Each engine on each side of the rule, the next run without the option, and each refusal.
- **FS-012.6.14** Verifies FS-012.3.14. With Qwen3-8B running on llama.cpp on an 8 GB GPU, `--backend vllm` picks Qwen3-4B-AWQ.

By hand:

| Item | Case | Where |
|---|---|---|
| **FS-012.6.5** | Docker Desktop from WSL2, llama.cpp on the GPU: `setup --yes` on a root-owned cache repairs it, serves, and `hf download` works. A second `setup --yes` reuses the server. | This PC, with the GPU free |
| **FS-012.6.6** | The same with a missing cache folder, and with a user whose uid is not 1000 | This PC |
| **FS-012.6.7** | Docker Desktop from Windows: the running container is reused, not replaced | This PC |
| **FS-012.6.8** | Docker Engine | This PC, in a second WSL2 distro |
| **FS-012.6.9** | Rootless Podman, and rootless Docker: no `--user`, files belong to the user | This PC, in that distro; without the GPU if CDI is not set up |
| **FS-012.6.10** | vLLM serves as the user: `setup --backend vllm`, which picks Qwen3-4B-AWQ with 7 GB free. A plain `setup` then goes back to llama.cpp | This PC, with the GPU free |
| **FS-012.6.11** | vLLM as `setup` picks it by itself, with a real model | The 24 GB machine |
| **FS-012.6.12** | Team mode with tensor parallelism | A machine with two or more GPUs |

## 7. Decomposition and dependencies

One pull request.

## 8. Open questions

None. User decisions of 2026-12-28:

- Setup repairs a root-owned cache by itself.
- The containers keep using only `~/.cache/huggingface`.
- A running root server is replaced through the usual question.
- The 24 GB rule gets an override, `setup --backend`, which is not remembered, so that vLLM can be tested on this PC.
- This merges once vLLM serves a model as the user on this PC. The check on the 24 GB machine stays open.

To confirm during the build, since it was not tested for this spec:

- `userns-remap` and Docker Desktop on Linux: the table in FS-012.3.1 rests on how they are known to work.
- Linux machines whose `/dev/nvidia*` files are not open to every user. There, a container without root may lose the GPU.

## 9. Deprecations

None.

## 10. Changelog

- 2026-12-28: created as a draft, with the decisions above.
- 2026-12-28: built. Checked in WSL2 with Docker Desktop, through `VLLMManager` in a scratch home and on the CPU: a cache and a `~/.cache` that root owned were given back in about a second, and llama.cpp then downloaded a small model and answered as uid 1000. The checks by hand followed.
- 2026-12-28: checks by hand on the RTX 3060 Ti, in WSL2 with Docker Desktop. FS-012.6.10 passes, so this can merge: `setup --backend vllm --yes` gave back the real cache (199 entries of root, 38 GB), and vLLM served as uid 1000. With 5.8 GB free it picked Qwen3-0.6B; Qwen3-4B-AWQ served with `--models` and an 8k context. The same command again reused the server, and `hf download` wrote to a model folder that root had owned. A plain `setup` went back to llama.cpp, which served Qwen3-4B on the GPU as uid 1000. That also covers FS-012.6.5, except that the repair ran before vLLM instead of llama.cpp and the second run was vLLM's. Open: FS-012.6.6 to FS-012.6.9, FS-012.6.11 and FS-012.6.12.
- 2026-12-28: more checks by hand, in a WSL2 distro made for them, on the CPU with a small model. FS-012.6.8 passes on Docker Engine 29.1.3, and with it FS-012.6.6: for uid 4321, a cache and a `~/.cache` that root owned were given back and llama.cpp served as that uid. FS-012.6.9 passes on rootless Docker 29.1.3 and rootless Podman 4.9.3: no `--user`, and every file belongs to the user. On Podman 4 a second setup failed, because its `ps` has no `.Label`; fixed. Open: vLLM with a uid its image does not know, FS-012.6.7, FS-012.6.11 and FS-012.6.12.
- 2026-12-31: checks by hand on a rented RTX 4090, Ubuntu 22.04 with rootful Docker. FS-012.6.11 passes: a first `setup --yes` picked vLLM with Qwen3-14B-AWQ by itself and was ready in 2 minutes, and a tool call through the router worked. vLLM ran as uid 1002, which its image does not know, and every file in the cache belonged to that user. Open: FS-012.6.7 and FS-012.6.12.
