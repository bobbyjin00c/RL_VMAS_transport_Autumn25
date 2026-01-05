# Overview

This project is a reproduction and extension of multi-agent reinforcement learning algorithms based on the VMAS (Vectorized Multi-Agent Simulator) framework.

We reproduce **CPPO, IPPO, MAPPO**, and further implement an optimized **MAPPO with reward shaping**(MAPPO-RS).

As a bonus task, we extend the Transport scenario to support variable numbers of agents and evaluate cooperative scalability.

All implementations are integrated directly into the VMAS source code to ensure full compatibility with vectorized multi-agent environments.

## Project Structure

**Overall** experiments/ **Directory**
```txt
experiments/
├── transport/
│   ├── common/
│   │   └── env_wrapper.py    # Unified wrapper for VMAS environments
│   ├── cppo/
│   │   ├── models/
│   │   ├── trainer.py
│   │   └── eval.ipynb
│   ├── ippo/
│   │   ├── models/
│   │   ├── trainer.py
│   │   └── eval.ipynb
│   └── mappo/
│       ├── models/
│       ├── trainer.py
│       └── eval.ipynb
│
├── optimized/
│   ├── mappo_rs/
│   │   ├── trainer.py
│   │   ├── reward_shaping.py   # Cooperative and subgoal-based reward shaping
│   │   └── eval.ipynb
│   └── bonus/
│       └── train.py   # based on MAPPO algorithm 

```

## Installation & Setup
### 1. Clone VMAS Repository
```bash
git clone https://github.com/proroklab/VectorizedMultiAgentSimulator.git
cd VectorizedMultiAgentSimulator
```
**All project files are placed inside the VMAS repository.**

### 2. Create Environment & Install Dependencies
```bash
pip install -r requirements.txt
```

# Running Experiments
### 1. Baseline Algorithms (CPPO / IPPO / MAPPO)
```bash
python experiments/transport/mappo/trainer.py
python experiments/transport/ippo/trainer.py
python experiments/transport/cppo/trainer.py
```

### 2.Optimized MAPPO with Reward Shaping
```bash
python experiments/optimized/mappo_rs/trainer.py
```


## Additional Notes
All experimental results, learning curves, success rates, and detailed analyses are provided in the corresponding *eval.ipynb* **notebooks** under each experiment directory.

These notebooks can be opened and executed directly for result inspection and reproduction.