# 🏥 Health Care Patient Follow-Up Agent

An Agentic AI solution for proactive patient follow-up in a healthcare setting using multiple LLM-powered specialist agents.

This project was developed as part of a Data Scientist technical assessment. It demonstrates how multiple AI agents can collaborate to perform clinical risk assessment, care coordination, and patient follow-up recommendations.

---

## 📌 Problem Statement

Healthcare providers often manage hundreds or thousands of chronic disease patients. Identifying high-risk patients and ensuring timely follow-up is a repetitive and time-consuming process.

This project automates that workflow by using multiple AI agents that independently analyze different aspects of patient data before generating a unified recommendation.

---

## 🏗️ Solution Architecture

The system consists of three specialist agents:

### 1. Risk Assessment Agent
Responsible for evaluating the patient's clinical condition using:

- Diagnosis
- Laboratory results
- Vital signs
- Clinical notes

Output:
- Clinical risk level
- Risk factors
- Clinical summary
- Follow-up recommendation

---

### 2. Care Coordination Agent

Responsible for evaluating patient adherence using:

- Previous appointment history
- Missed appointments
- Last visit
- Next scheduled visit

Output:
- Follow-up status
- Adherence risk
- Coordination summary
- Recommended outreach action

---

### 3. Clinical Recommendation Agent

Combines the outputs of both specialist agents to generate:

- Overall priority
- Patient assessment
- Recommended action
- Follow-up timeframe
- Patient-friendly recommendation

---

## 📂 Project Structure

```
.
├── .gitignore
├── agent.py                  # Multi-agent healthcare workflow
├── main.py                   # Entry point
├── requirements.txt          # Python dependencies
├── data.csv                  # Original dataset
├── data_updated.csv          # Processed dataset
├── Data_load_&EDA.ipynb      # Data loading & preprocessing notebook
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone <repository_url>
cd HealthCare-followUP-Agents
```

Create a virtual environment

```bash
conda create -p venv python=3.11
```

Activate the environment

### Windows

```bash
conda activate ./venv
```

### Linux / macOS

```bash
conda activate ./venv
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configure OpenAI API Key

Set your OpenAI API key as an environment variable.

### Windows (PowerShell)

```powershell
$env:OPENAI_API_KEY="your_api_key"
```

### Windows (Command Prompt)

```cmd
set OPENAI_API_KEY=your_api_key
```

### Linux / macOS

```bash
export OPENAI_API_KEY=your_api_key
```

---

## ▶️ Running the Project

Run

```bash
python main.py
```

---

## 📊 Dataset

The project uses patient records containing:

- Demographic information
- Diagnosis
- Laboratory results
- Vital signs
- Clinical notes
- Appointment history

The notebook `Data_load_&EDA.ipynb` performs:

- Data loading
- Basic exploratory analysis
- Feature preparation
- Dataset preprocessing

---

## 📁 Files

| File | Description |
|------|-------------|
| `agent.py` | Defines the multi-agent healthcare workflow |
| `main.py` | Executes the selected workflow |
| `Data_load_&EDA.ipynb` | Data loading, preprocessing and EDA |
| `data.csv` | Raw patient dataset |
| `data_updated.csv` | Processed dataset |
| `requirements.txt` | Project dependencies |

---

## 🤖 Agent Workflow

```
                Patient Record
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
 Risk Assessment Agent      Care Coordination Agent
        │                             │
        └──────────────┬──────────────┘
                       │
                       ▼
      Clinical Recommendation Agent
                       │
                       ▼
      Final Care Recommendation
```

---

## 🛠️ Technologies Used

- Python
- OpenAI GPT-4o Mini
- AutoGen
- Pandas
- AsyncIO

---

## 📌 Features

- Multi-agent architecture
- Parallel execution using AsyncIO
- Structured JSON outputs
- Modular object-oriented design
- Prompt engineering for healthcare workflows
- Easy to extend with additional specialist agents


---

## 👨‍💻 Author

**Rishi Bhardwaj**

