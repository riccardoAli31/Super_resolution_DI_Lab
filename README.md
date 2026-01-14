# Super-Resolution Uncertainty Quantification Project

Methods of Uncertainty Quantification for Super-Resolution in (Domain-Shifted) Satellite Imagery

---


> ### ⚠️ **[→ JUWELS Cluster Setup Guide ←](wiki/juwels-cluster-setup.md)** ⚠️
> 
> **Everyone must complete this setup before working on the cluster!**


---

## 🔗 External Resources

### Project Resources
- [Miro Board](https://miro.com/welcomeonboard/UUZBbngvbmhHbEdxbkNwTnE2MGtBcE9pazV5T3NMVWRVaFAvWjRzQWUxNGtINmpsV0Z6MVBCQlFtQm10SWZJTUZlVDk0ck0zTDUycHZHL0ZHRDRpNWVSYVI0VHlXWHkvdGptZDMwS1NNbDhxWGtUVG1qSWtIVVBtOFA3TDc0M3VzVXVvMm53MW9OWFg5bkJoVXZxdFhRPT0hdjE=?share_link_id=487485193569)
- [Presentation Month 1](https://1drv.ms/p/c/299fb8deca5794aa/EXuzGKEQtRhDhQE8BJF90GEB4G-LuUGaWpflZE7vXWN2HA?e=kNjewg)
- [Experiment Flowchart](https://app.diagrams.net/#G1jdMnUKyHKfwqcSInnAFxZb9-tAq5VV-H#%7B%22pageId%22%3A%22yKl1NuXixD-K-ZRi7sT1%22%7D)

### Technical Documentation
- [FZ-Jülich Documentation](https://apps.fz-juelich.de/jsc/hps/juwels/index.html)
- [OpenSR Test Repository](https://github.com/ESAOpenSR/opensr-test)
  
### Autoencoder Information
- [SGC-VQGAN: Towards Complex Scene Representation via Semantic Guided Clustering Codebook](https://arxiv.org/abs/2409.06105)
  

## 📖 Wiki / Documentation

- [JUWELS Cluster Setup](wiki/juwels-cluster-setup.md) - Initial setup for working on the cluster

- [New Environment on JUWELS](wiki/conda_env.md) - Setting up a new python environment on the cluster
  
- [Daily Workflow](wiki/daily-workflow.md) - Day-to-day workflow on the cluster

- [ShareLaTeX Setup](wiki/sharelatex-setup.md) - Configure the report submodule
  
- [Git Workflow](wiki/git-workflow.md) - Branch strategy and collaboration guidelines
  
- [VS Code Remote-SSH on Windows 11](wiki/vscode-remote-ssh-windows.md) - Connect to JUWELS via VS Code

- [VQGAN Autoencoder Details](wiki/vqgan_autoencoder.md) - Training config and data paths for the VQGAN model

- [ResShift Model Details](wiki/resshift_model.md) - Training config and data paths for the ResShift model


## 📝 Meeting Logs
**[Click here to open the meeting logs directory](wiki/meetings/)**

- [2025-11-20 - Weekly](wiki/meetings/2025-11_20-weekly.md)
- [2025-11-13 - Weekly](wiki/meetings/2025-11_13-weekly.md)
- [2025-11-11 - Fournasier 1](wiki/meetings/2025_11_11-fournasier_1.md)
- [2025-11-08 - Fournasier Meeting 1 Preparation](wiki/meetings/2025_11_08-fournasier_1_preparation.md)
- [2025-11-06 - Data Overview Meeting](wiki/meetings/2025_11_06-data_introduction.md)
- [2025-11-02 - Weekly](wiki/meetings/2025_11_02-weekly.md)
- [Meeting Template](wiki/meetings/template.md)


## 🛠️ VS Code Extensions

- Markdown All in One
- Markdown Preview Mermaid Support

## 📁 Project Structure

```
TUM_DI_Lab_DLR/
├── wiki/              # Documentation and guides
│   └── meetings/      # Meeting notes and logs
├── code/              # Source code (on cluster)
├── data/              # Datasets (NOT tracked - Juwels only)
├── models/            # Model checkpoints (NOT tracked - Juwels only)
└── report/            # LaTeX documentation
```

## 📧 Contact

For questions or coordination, reach out to us via slack or write a mail to timo.weiss@tum.de.

