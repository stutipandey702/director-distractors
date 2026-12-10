Director with Exogenous Distractors
===================================

Research fork of [Director][project] (Hafner et al., 2022) that studies how a
hierarchical world-model agent copes with **exogenous visual distractors**:
image content the agent's actions do not affect and that carries no reward.
It compares Director's default reconstruction objective with removing
reconstruction and with replacing it by a multi-step inverse-dynamics model
(IDM).

[project]: https://danijar.com/director/

Setup
-----

Training runs in the CHTC container `docker://brahmasp1/director:latest6`
(TensorFlow 2, `dm_control`, MuJoCo). To build an equivalent image yourself,
use [`embodied/Dockerfile`](embodied/Dockerfile); for a bare environment,
`pip install -r requirements.txt`.

The video distractors read every `.mp4` in `dataset/juggling/`. The clips are
not included, since the videos belong to their YouTube uploaders. The study
used 10 juggling videos from the Kinetics dataset; to recreate the folder,
download juggling videos with
[kinetics-downloader](https://github.com/Showmax/kinetics-downloader) and
place the `.mp4` files there. Live logging needs a wandb key in
`$WANDB_API_KEY` or `~/.netrc`.

Environments
------------

| Condition | Pin Pad | DMC | What changes |
|---|---|---|---|
| Clean | `pinpad` | `dmc-baseline` | Nothing |
| Video | `pinpad-video` | `dmc-videopool` | Juggling video replaces the white floor (Pin Pad: one clip, 500 frames, looped) or the sky (DMC: a 1,000-frame pool from random clip segments, random start each episode) |
| Diamonds | `pinpad-diamonds` | `dmc-diamonds` | Seven colored diamonds move across the frame |
| Other | `pinpad-color`, `pinpad-saturation`, `pinpad-distractors` | `dmc-video`, `dmc-color`, `dmc-saturation` | Not used in the study |

The agent and other task objects are always drawn on top of the distractor.
`--env_alpha` is the fraction of the original image kept (0 = full
distractor). All runs in the study use `--env_alpha 0`. Most distractors are
generic wrappers in
[`embodied/envs/distractor_wrapper.py`](embodied/envs/distractor_wrapper.py).

Methods
-------

Selected with `--project_name`, which names a section of
[`condor_cfg.yaml`](condor_cfg.yaml):

| `--project_name` | Run prefix | World-model objective |
|---|---|---|
| `hrl` | `OG` | Director (reconstruction) |
| `norecon` | `NORECON` | No reconstruction gradient into the state; decoder trained on `stop_gradient(s_t)` as a probe |
| `idm` | `IDM` | IDM on projected encoder features, plus a head that predicts those features from `s_t` |
| `idms` | `IDMS` | IDM on the world-model state `s_t` |

The IDM settings are under `idm:` in
[`configs.yaml`](embodied/agents/director/configs.yaml).

Running
-------

On CHTC (one HTCondor job per seed; each job returns a zip of its logdir):

```sh
python run_condor.py results \
  --config condor_cfg.yaml \
  --project_name idm \
  --env_name dmc-videopool \
  --task dmc-videopool_cartpole_swingup_sparse \
  --env_alpha 0 \
  --num_trials 4 \
  --use_gpu true \
  --condor
```

For other tasks, change `--env_name` and `--task` (for example `pinpad-video`
and `pinpad-video_three`). `run_names.py` maps run folders to `<METHOD>_<DOMAIN>_<DISTRACTOR>_<SEED>`.

Locally, inside the container, pass the method's `condor_cfg.yaml` entries as
flags (here `norecon`):

```sh
python embodied/agents/director/train.py \
  --logdir ~/logdir/$(date +%Y%m%d-%H%M%S) \
  --configs dmc-diamonds \
  --task dmc-diamonds_walker_walk \
  --env_alpha 0 \
  --grad_heads reward,cont
```

Helper scripts: `extract_tb_images.py` (TensorBoard images to PNG),
`plot_ci.py` (learning curves with confidence intervals), `backfill_wandb.py`
(upload `metrics.jsonl` from runs that did not stream), `rollout.py` (GIF of a
random policy, to check what the agent sees).

Logged data
-----------

Metrics stream to the wandb project `director-distractors`. Main images:

| wandb name | Shows |
|---|---|
| `episode/policy_image_with_goal` | Observation next to the decoded goal the agent pursued |
| `episode/policy_latents` | Observation, decoded state, decoded goal, skill code and stochastic state for one episode |
| `report/openl_image` | Reconstruction for 5 frames, then open-loop prediction (truth / model / error) |
| `report/task_subgoal_image` | Observation next to the manager's most likely goal |
| `report/task_impl_{manager,prior,replay}_image` | Start state, goal, and the worker's imagined rollout toward it |

Every `train.latent_every` (2.5e5) steps, one episode's observations, states,
skills and decoded goals are saved to `latents/step_<step>.npz` in the run
folder.

Credits
-------

- **Distractor study, environments and experiments:** Stuti Pandey
  (University of Wisconsin–Madison).
- **Research infrastructure fork:** Brahma S. Pavse
  ([brahmasp/director](https://github.com/brahmasp/director)): CHTC and
  HTCondor support; Rooms, Hallway and MiniHack environments.
- **Director:** Danijar Hafner, Kuang-Huei Lee, Ian Fischer and Pieter Abbeel
  ([danijar/director](https://github.com/danijar/director)).
- **IDM code:** derived from the official ACRO code (Islam et al., 2022,
  [manantomar/agent-centric-representations](https://github.com/manantomar/agent-centric-representations)).
- **Distractor design:** follows the natural-video setting of DBC (Zhang et
  al., 2021,
  [facebookresearch/deep_bisim4control](https://github.com/facebookresearch/deep_bisim4control)).
- **Videos:** 10 juggling videos from Kinetics (Kay et al., 2017), downloaded
  with [Showmax/kinetics-downloader](https://github.com/Showmax/kinetics-downloader).
  They remain under their original YouTube licenses and are not
  redistributed here.
- **DeepMind Control Suite:** Tassa et al., 2018, via
  [`dm_control`](https://github.com/google-deepmind/dm_control).

### AI assistance

Parts of this codebase, including the IDM implementation, analysis and
plotting scripts, and documentation, were written with the help of Claude
(Anthropic) through Claude Code. All AI-assisted code was reviewed, tested
and run by the author, who is responsible for its correctness.

Citation
--------

If you use this code, please cite Director and the works above:

```
@article{hafner2022director,
  title={Deep Hierarchical Planning from Pixels},
  author={Hafner, Danijar and Lee, Kuang-Huei and Fischer, Ian and Abbeel, Pieter},
  journal={Advances in Neural Information Processing Systems},
  year={2022}
}

@article{islam2022acro,
  title={Principled Offline RL in the Presence of Rich Exogenous Information},
  author={Islam, Riashat and Tomar, Manan and Lamb, Alex and Efroni, Yonathan and
          Zang, Hongyu and Didolkar, Aniket and Misra, Dipendra and Li, Xin and
          van Seijen, Harm and Tachet des Combes, Remi and Langford, John},
  journal={arXiv preprint arXiv:2211.00164},
  year={2022}
}

@inproceedings{zhang2021learning,
  title={Learning Invariant Representations for Reinforcement Learning without Reconstruction},
  author={Zhang, Amy and McAllister, Rowan and Calandra, Roberto and Gal, Yarin and Levine, Sergey},
  booktitle={International Conference on Learning Representations},
  year={2021}
}

@article{kay2017kinetics,
  title={The Kinetics Human Action Video Dataset},
  author={Kay, Will and Carreira, Joao and Simonyan, Karen and Zhang, Brian and
          Hillier, Chloe and Vijayanarasimhan, Sudheendra and Viola, Fabio and
          Green, Tim and Back, Trevor and Natsev, Paul and Suleyman, Mustafa and
          Zisserman, Andrew},
  journal={arXiv preprint arXiv:1705.06950},
  year={2017}
}

@article{tassa2018deepmind,
  title={DeepMind Control Suite},
  author={Tassa, Yuval and Doron, Yotam and Muldal, Alistair and Erez, Tom and
          Li, Yazhe and Casas, Diego de Las and Budden, David and Abdolmaleki, Abbas and
          Merel, Josh and Lefrancq, Andrew and Lillicrap, Timothy and Riedmiller, Martin},
  journal={arXiv preprint arXiv:1801.00690},
  year={2018}
}
```
