# deepep-tests

## Deepep Tests on Crusoe Managed Kubernetes
This repository has the Dockerfile used to build a container image for testing DeepEP performance on Crusoe Managed Kubernetes

## Prerequisite
The container image should be used with a Crusoe Managed Kubernetes, with either Hopper or Blackwell Node Pools (H100, H200, B200), and GPU Operators with GDRcopy, peermem, and NVIDIA kernel parameters configured if using IBGDA, as listed under Software requirements for NVSHMEM [here](https://docs.nvidia.com/nvshmem/release-notes-install-guide/install-guide/abstract.html#software-requirements).

## Container Image Details
The container images built from Dockerfile has the following software:

Main Dockerfile:
- Base Image: NVIDIA PyTorch 25.10 (CUDA 13, Driver 580, Torch 2.9, NCCL 2.27.7)
- NVSHMEM 3.4.5
- GDRCOPY 2.5
- DeepEP using Hybrid-EP branch (as the newest DeepEP uses NCCL GIN instead of NVSHMEM)

Dockerfile.ngc2606:
- Base Image: NVIDIA PyTorch 26.06 (CUDA 13.2, Driver 595, Torch 2.12)
- NVSHMEM 3.6.5
- GDRCOPY 2.5
- DeepEP using Hybrid-EP branch

## :warning: **DISCLAIMER**

This container is a community resource and is not **officially supported, endorsed, or maintained by Crusoe**. While we make reasonable, best-effort attempts to maintain and update base images and dependencies, this container is provided "AS IS" without warranties of any kind. You use this software entirely at your own risk.