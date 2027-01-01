# GitHub Repo Metadata (About + Topics)

Copy-paste commands to sync the GitHub `About` block and topics for
[`prabhatkumar95/helmet-cam-vod-flow`](https://github.com/prabhatkumar95/helmet-cam-vod-flow).

## The typo being fixed

The current About description contains a stray 6-space run inside
`YOLO-based vision␣␣␣␣␣␣models`:

```text
A modular framework for Vulnerable Object Detection (VOD) from helmet cam videos, combining YOLO-based vision      models with Optical Flow analysis for movement-aware object tracking.
```

The command below keeps the wording identical but collapses the run to a single
space (and the repo currently has **0 topics**, so all 10 are attached fresh).

## One-shot command (description + all 10 topics)

```bash
gh repo edit prabhatkumar95/helmet-cam-vod-flow \
  --description "A modular framework for Vulnerable Object Detection (VOD) from helmet cam videos, combining YOLO-based vision models with Optical Flow analysis for movement-aware object tracking." \
  --add-topic computer-vision \
  --add-topic adas \
  --add-topic optical-flow \
  --add-topic bytetrack \
  --add-topic motorcycle-safety \
  --add-topic indian-traffic \
  --add-topic knowledge-distillation \
  --add-topic pytorch \
  --add-topic monocular-depth \
  --add-topic autonomous-vehicles
```

## Verify afterwards

```bash
gh repo view prabhatkumar95/helmet-cam-vod-flow --json description,repositoryTopics
```

Expected topics (10): `computer-vision`, `adas`, `optical-flow`, `bytetrack`,
`motorcycle-safety`, `indian-traffic`, `knowledge-distillation`, `pytorch`,
`monocular-depth`, `autonomous-vehicles`.