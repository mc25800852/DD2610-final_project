# Isolation audit of the session logs (2026-11-29)

Method: a script read the 7 session logs of this project folder (the main thread and its side threads), de-duplicated tool calls by id
(317 calls up to the audit) and listed web-capable tool calls, shell commands containing network or repository keywords, file reads
outside the working and scratch folders, and writes outside them. Models recorded: `claude-opus-5-5` (186 calls),
`claude-sonnet-5-5` (131 calls).

## External access found
| Date | What | Purpose | Authorisation |
|---|---|---|---|
| 2026-11-21 | OpenML API metadata and the two ARFF data files (ids 44120, 44089) | data provenance and local debugging | user's dataset instructions |
| 2026-11-29 | arxiv.org title search and abstract listing; the ar5iv HTML page of arXiv 2312.08589 (estimator paper, ReCalX ref [51]/[20]) | CE_KL estimator | user, same day (SPEC_CEKL_r0.md §0) |

The Kaggle notebooks, run by the user, also download the same OpenML data.

## Not found
- No web search, repository clone, package install from a repository, or visit to a code-hosting site.
- No tool call read another group member's code or results. Source documents read outside the working folder: the main paper, the
  appendix and (2026-11-29, for scoping) the group proposal, which prints the official code URL; it was not opened.
- No file writes outside the working, scratch and assistant-memory folders by the Write/Edit tools.

## Other observations
- A side thread used the app's own session-history search and event listing to look up a sentence from this project's main thread.
- Side threads mainly answered questions; their user messages are in `PROMPTS.md`, their replies are not archived.

## Limits
- Keyword and tool-name based: it would not detect network access hidden inside a script under another name.
- Covers only these session logs: not other project folders, anything done outside the assistant (browser, Kaggle, chat tools, pasted
  advice), or what the models learned in training.
- File paths read by shell commands were checked only through a path listing, not command by command.

## Update for v3: activity from the v2 freeze (2026-11-29 11:55 UTC) to 2026-12-01 11:11 UTC
Same script and method, restricted to calls after the v2 freeze: 81 tool calls (385 in total at that point), all in the main
thread (`ba411d26`), model `claude-sonnet-5-5`.

- No web-capable tool call. One shell command matched the network keywords: the command that wrote the audit script, whose search
  pattern contains them.
- No Read call and no Write/Edit outside the working, scratch and memory folders.
- Shell commands read, outside those folders: the user's result files (`img_out.zip`, `img_3a_0_100.zip` in the downloads folder;
  `img_3a_200.zip` and the copies of our two code files that Kaggle wrote, in the course folder's `results/`) and this project's
  own session-log folder.

### External access made by the user-run Kaggle notebooks (image experiment)
| What | Note |
|---|---|
| ImageNet competition data (*ImageNet Object Localization Challenge*) | data only |
| torchvision DenseNet121 weights from download.pytorch.org | the paper names torchvision pretrained weights |
| `captum` / `quantus` installed with pip (`--no-deps`) only if missing | whether an install happened was not recorded |

Installed source and signatures of Captum, scikit-image, torchvision and Quantus (libraries the paper names, or needed to run
them) were read from the pilot's `library_info.txt`, as approved with stages 0-3a. This is third-party library code, not a ReCalX
implementation.

### Additional limit
Another assistant project folder exists for this app workspace (name dated 2026-11-15). Neither audit examined it.
