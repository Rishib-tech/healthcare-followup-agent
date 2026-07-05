from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination 
from dotenv import load_dotenv
from autogen_agentchat.base import TaskResult
from autogen_agentchat.ui import Console
import os
import asyncio
import json
import pandas as pd

load_dotenv()

# Define Agent Tools & Implement the Agentic Loop
# Multi-agent system for patient risk assessment, care coordination,and follow-up recommendation generation.
class MediCareAgent:

    # Initialize the language model, define input features, and create all specialist agents.
    def __init__(self):
        self.model_client = OpenAIChatCompletionClient(
            model="gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY")
        )

        self.risk_assessment_factors = [
            "gender",
            "age",
            "diagnosis",
            "lab_test",
            "lab_result",
            "vitals_bp_systolic",
            "vitals_bp_diastolic",
            "vitals_heart_rate",
            "vitals_spo2",
            "notes"
        ]

        self.records = ['missed_last_appointment', 'days_since_last_visit','last_visit_date', 'next_scheduled_visit']

        self._build_agents()

    # Create and configure the specialist agents used throughout the patient analysis workflow.
    def _build_agents(self):
        
        # Agent 1: Performs clinical risk assessment.
        self.risk_assessment_agent = AssistantAgent(
            name="risk_assessment_agent",
            model_client=self.model_client,
            description="Analyzes patient health records and determines clinical risk.",
            system_message=f"""
            
            You are a clinical risk assessment assistant.
        
            Assess patient risk using ONLY these fields:
            {", ".join(self.risk_assessment_factors)}
            
            Use diagnosis, vitals and lab results together, comparing values with normal adult reference ranges. Do not invent missing information; mention if unavailable.
            
            Assign exactly one risk level: Low, Medium or High, explain the reasoning, and recommend whether follow-up is needed.
            
            Return ONLY valid JSON:
            {{
              "risk_level":"",
              "summary":"",
              "risk_factors":[""],
              "recommendation":""
            }}
            """
            )

        # Agent 2: Evaluates follow-up adherence and care coordination needs.
        self.care_coordination_agent = AssistantAgent(
            name="care_coordination_agent",
            model_client=self.model_client,
            description="Evaluates patient follow-up adherence.",
            system_message=f"""
            You are a Care Coordination Specialist.
            
            Use ONLY: last_visit_date, next_scheduled_visit, days_since_last_visit, missed_last_appointment.
            
            Do NOT evaluate diagnosis, labs, medications, vitals, or provide medical advice.
            
            Determine:
            1. Follow-up status (On Schedule, Due Soon, Overdue)
            2. Adherence risk (Low, Moderate, High)
            3. Scheduling concerns
            4. Care coordination actions
            5. Patient outreach (None, SMS Reminder, Phone Call, Nurse Follow-up)
            
            Return ONLY valid JSON:
            {{"follow_up_status":"","adherence_risk":"","coordination_summary":"","recommended_coordination_action":"","patient_outreach":""}}
            """
            )

        # Agent 3: Combines specialist outputs into a final recommendation.
        self.clinical_recommendation_agent = AssistantAgent(
            name="clinical_recommendation_agent",
            model_client=self.model_client,
            description="Combines risk assessment and care coordination into a final care plan.",
            system_message=f"""
            
            You are a Clinical Decision Coordinator.
            
            Combine the outputs of the Risk Assessment Agent and Care Coordination Agent into one patient-specific recommendation. Base your response ONLY on their outputs, do not repeat their analyses, and resolve any conflicts logically.
            
            Return ONLY valid JSON:
            {{
              "priority":"Routine | Moderate | Urgent | Immediate",
              "overall_assessment":"",
              "recommended_action":"",
              "follow_up_timeframe":"",
              "patient_message":"",
              "reasoning":""
            }}
            """
            )
        
    # Format the patient's clinical information into a prompt for the Risk Assessment Agent.    
    def _risk_prompt(self,row):
        return f"""
        Gender: {row['gender']}
        Age: {row['age']}
        Diagnosis: {row['diagnosis']}
        
        Lab Test: {row['lab_test']}
        Lab Result: {row['lab_result']}
        
        Blood Pressure: {row['vitals_bp_systolic']}/{row['vitals_bp_diastolic']}
        Heart Rate: {row['vitals_heart_rate']}
        SpO2: {row['vitals_spo2']}
        
        Clinical Notes:
        {row['notes']}
        """

    # Format the patient's appointment history into a prompt for the Care Coordination Agent.
    def _care_prompt(self,row):
        return f"""
        Last Visit: {row['last_visit_date']}
        Next Scheduled Visit: {row['next_scheduled_visit']}
        Days Since Last Visit: {row['days_since_last_visit']}
        Missed Last Appointment: {row['missed_last_appointment']}
        """

    # Execute the Risk Assessment and Care Coordination agents concurrently and parse their JSON responses.
    async def _run_specialists(self, row):
        # Run both specialist agents in parallel.
        risk, care = await asyncio.gather(
            self.risk_assessment_agent.run(task=self._risk_prompt(row)),
            self.care_coordination_agent.run(task=self._care_prompt(row)),
        )
        
        # Convert the agents' JSON responses into Python dictionaries.
        return (
            json.loads(risk.messages[-1].content),
            json.loads(care.messages[-1].content),
        )

    # Generate a comprehensive patient care recommendation by combining outputs from both specialist agents.    
    async def process_patient(self,row):
        # Obtain assessments from both specialist agents.
        risk_result, care_result = await self._run_specialists(row)

        # Send both assessments to the final decision-making agent.
        final_prompt = await self.clinical_recommendation_agent.run(
            task=f"""
            Risk Assessment:
            {json.dumps(risk_result)}
            
            Care Coordination:
            {json.dumps(care_result)}
            
            Using only these outputs, generate the final patient care recommendation.
            """
                    )
        # Return the complete patient analysis.
        return {
            "risk_assessment": risk_result,
            "care_coordination": care_result,
            "clinical_recommendation": json.loads(final_prompt.messages[-1].content),
        }

    # Generate an outreach plan for patients who have missed or delayed follow-up appointments.
    async def missed_followup(self, row):
        
        # Retrieve clinical and care coordination assessments.
        risk, care = await self._run_specialists(row)
        # Generate a patient outreach strategy based on the assessments.
        result = await self.clinical_recommendation_agent.run(
            task=f"""
            Risk: {json.dumps(risk)}
            
            Care: {json.dumps(care)}
            
            If the patient missed appointments or is overdue, generate an outreach plan.
            
            Return ONLY JSON:
            {{
              "requires_follow_up": true,
              "priority":"",
              "contact_method":"",
              "message":"",
              "reason":""
            }}
            """
                    )

        # Return the follow-up recommendation.
        return json.loads(result.messages[-1].content)

