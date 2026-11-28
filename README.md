# PC-SOLUTION

All 24 parallel computing lab questions are organized in three folders. The numbered files follow the order of the assignment PDFs. Start with the setup steps in the folder you need, then follow the commands under your question.

| Assignment | Questions | Setup and commands |
| --- | ---: | --- |
| MPI and sockets | 10 | [01-MPI](01-MPI/README.md) |
| Pthreads and OpenMP | 10 | [02-Pthreads-OpenMP](02-Pthreads-OpenMP/README.md) |
| CUDA | 4 | [03-CUDA](03-CUDA/README.md) |

## 1. Set up Ubuntu

On Windows 10 or 11, open PowerShell as administrator and run:

```powershell
wsl --install -d Ubuntu
```

Restart Windows if prompted. Open Ubuntu from the Start menu and create your Ubuntu username and password. If you already use Ubuntu or another suitable Linux distribution, start in its terminal. The package commands in this repo are for Ubuntu.

[Microsoft WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)

## 2. Get the files

Run these commands in **Ubuntu**, from your home directory:

```bash
cd ~
sudo apt update
sudo apt install git
git clone https://github.com/25mcmc34-kumarshivam/PC-SOLUTION.git
cd PC-SOLUTION
```

You can also use GitHub's **Code → Download ZIP**. Extract it, open the extracted repository folder in PowerShell, then run wsl to open the same folder in Ubuntu.

## 3. Set up and run an assignment

- **MPI and Pthreads/OpenMP** run on a regular PC. Install the packages listed in that folder's README. Run the sample commands and save your own output and timings.
- **CUDA** needs a compatible NVIDIA GPU. The CUDA README gives both a local setup and a Colab T4 setup. With Colab you can start directly from the CUDA instructions, without installing WSL.

For local MPI runs, process counts represent ranks on one machine. If your assignment requires physical multi-node benchmarks, use the lab cluster and record its node count and timings.

The CPU programs were tested locally. The CUDA kernels and benchmark cases ran on a Colab Tesla T4 in a combined program. This repo puts each question in its own source file. The original logs, measured results, and image outputs are in the [run evidence repository](https://github.com/25mcmc34-kumarshivam/Parallel-Computing-Programs/blob/main/RUNS.md).
