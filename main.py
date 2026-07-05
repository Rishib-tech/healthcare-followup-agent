
from agent import MediCareAgent
import asyncio
import pandas as pd
import json

data = pd.read_csv("data_updated.csv")

# Execute the selected healthcare workflow for a given patient record.
async def main(patient, task="process_patient"):
    agent = MediCareAgent()

    # Map task names to their corresponding methods.
    tasks = {
        "process_patient": agent.process_patient,
        "missed_followup": agent.missed_followup,
    }

    # Validate the requested task.
    if task not in tasks:
        raise ValueError(f"Invalid task: {task}")
        
    # Run the selected workflow.
    result = await tasks[task](patient)

    # Display the formatted output.
    print(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    asyncio.run(main(data.iloc[0], task="process_patient"))