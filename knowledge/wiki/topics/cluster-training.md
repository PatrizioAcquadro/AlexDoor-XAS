# Official NVIDIA Cluster Training

## Runtime and application environments

The shared runtime is the unmodified NVIDIA
`nvcr.io/nvidia/isaac-lab:3.0.0-kitless` image, converted to SIF using NVIDIA's
[NGC/Singularity procedure](https://docs.nvidia.com/ngc/latest/ngc-catalog-user-guide.html#running-singularity-containers).
The [NVIDIA installation guide](https://docs.nvidia.com/isaaclab/isaac-lab/installation)
documents this image and a Linux driver minimum of `580.65.06`.
[NVIDIA's HPC guide](https://docs.nvidia.com/isaaclab/features/running-on-hpc-clusters)
allows cluster-specific scheduler resources and storage bindings.

One image is shared through `/depot/euge/data/pacquadr/nvidia-robot-learning/`.
Use a separate application environment so Diffusers and OpenCV stay outside
the simulator image. The October 2026 verification used the following paths
under that root. Stage the intended source revision before submitting new work.

| Component | Path |
|---|---|
| NVIDIA image | `images/isaac-lab-3.0.0-kitless.sif` |
| AlexDoor Python | `apps/alexdoor-xas-20261022/bin/python` |
| Original source snapshot | `sources/alexdoor-xas-f036e13` |
| Installed application requirements | `requirements/` |

The application used Python 3.12.3, PyTorch 2.11.0+cu130, Torchvision
0.26.0+cu130 and Diffusers 0.41.0. On October 22 the training and resume
checks passed on Gilbreth A100 and Gautschi H100. Both ran Newton Cartpole.
Only Gilbreth ran the bounded Warp camera and OvPhysX checks. These checks
do not qualify Alex003 contact or ZED sensing in a kit-less runtime. Local
records are under `outputs/generated/nvidia-cluster-readiness-20261022/`.

## Running a job

Use SSH aliases `gilbreth-purdue` or `gautschi-purdue` and account `euge`.
Resources used successfully were:

- Gilbreth: partition `a100-80gb`, QOS `normal`, one GPU, eight CPUs and 96 GB RAM.
- Gautschi: partition `ai`, QOS `normal`, one GPU and fourteen CPUs; site-default memory.

Set the Slurm working directory to the staged source and use the application
Python inside `singularity exec --nv`. Bind the application, data and output
paths. Confirm the active import points to the staged revision, especially
with editable installs. Use the [pilot](b1-policy-pilot.md) or
[full-task ACT](full-task-a1.md) arguments for the intended stage.

## Shared multi-GPU practice

Use the existing PyTorch **DDP/torchrun/NCCL** stack and isolated application
environment. Before a long run, measure the actual stage on one/two GPUs and
consider four when batch, memory and timings justify it. Preserve effective global
batch, episode/chunk semantics, masks, optimizer/sampler/RNG state and update
budget. Keep the project’s own learning rate and batch size. Prefer a suitable
single-node allocation and compare Gautschi H100 versus Gilbreth A100 using queue,
staging and end-to-end throughput. Parallel independent approved runs can be
better than extra ranks on a small-batch job. Report wall time and GPU-hours.
