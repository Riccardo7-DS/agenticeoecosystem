# Tools or code? First test

Does an agent do better science when it is given a validated tool, the same algorithm as a library, or only the written method? This package runs the smallest useful version of that question. It is separate from the PhiLiveBench code and changes nothing there. The design is in the [research design document](https://claude.ai/artifact/HwiRHKSBnBzf9GYaC6sJCY).

## What runs

Three tasks × four arms × five repeats = 60 runs. Repeat *n* uses the same synthetic scene in every arm.

| Arm | Written method | Extra help |
| --- | --- | --- |
| `tool` | yes | expert algorithms as MCP tools |
| `library` | yes | the same algorithms as a Python module |
| `code` | yes | none |
| `code_k0` | no, task text only | none |

Every arm can run Python in the sandbox and uses the same system prompt, agent loop and limits (30 turns, 100,000 generated tokens, 15 minutes).

| Task | Error it is built to expose |
| --- | --- |
| `ndwi` | reflectance offset ignored or applied twice |
| `s1_mean` | averaging backscatter in decibels |
| `ssm` | wrong scaling, no clipping, no urban or water mask |

## Run it

```bash
uv venv -p 3.12 && uv pip install -e '.[test]'
docker build -t tvc-sandbox:1 sandbox
.venv/bin/pytest -q                                    # no model needed
.venv/bin/tvc check --env ../../.env                   # isolation and endpoint
.venv/bin/tvc run --env ../../.env --repeats 1 --out results/trial
.venv/bin/tvc run --env ../../.env --out results/eve   # 60 runs; safe to stop and restart
.venv/bin/tvc report --out results/eve
```

`--env` reads `EVE_ENDPOINT`, `EVE_USERNAME` and `EVE_PASSWORD`. They never reach the sandbox, the tool server or the traces. For Apptainer, build a `.sif` from the image and pass `--backend apptainer --image <file>`.

## Labels

| Label | Meaning |
| --- | --- |
| `valid` | passes the hidden tests |
| `silent_error` | plausible output, wrong, and not flagged by the agent |
| `visible_error` | the agent said it failed, or was uncertain about a wrong or missing result |
| `crash` | no usable output, or a limit was reached |
| `justified_refusal` | unused here, since all three tasks can be done |

Failures of the endpoint or the sandbox are marked `infrastructure`, never scored, and repeated on the next start.

## Choices to know about

- **The loop is written out instead of using ADK.** ADK repairs malformed tool calls without telling the caller, and the existing code needed several patches for that. Here every malformed call is counted and every event reaches the disk at once.
- **Truth is planted by the generators.** It never comes from the expert library, so the library arms are not scored against themselves.
- **With the task text only, two choices for `ssm` are accepted:** scaling in linear power, and leaving out the urban and water mask.
- **With the task text only, averaging in decibels still counts as wrong** for `s1_mean`. Some may read the task that way, so report that failure separately.
- **The expert library follows the published formulas and was written for this study.** It is not a copy of the APEx services. The soil moisture method differs from the APEx one, which scales in linear power and does not clip.

- **Reasoning text is saved in the traces but not sent back** to the model on later turns. This may hold back models that rely on it.

## Trial

A trial on 31 December 2026 with Qwen3.6-27B, one run per cell, gave 11 valid runs and 1 silent error (`s1_mean` with the task text only, averaged in decibels). It showed that the test works. It does not compare the arms. After it, the `ndwi` metadata stopped saying that the offset is not applied, because that gave away the step the task tests.

## Limits

One author wrote the generators, the library and the second implementations used in the tests, so a shared misunderstanding is possible. An independent Earth observation expert should review them before any result is published. The scenes are synthetic and clean. Three tasks cannot show which arm is better in general.
