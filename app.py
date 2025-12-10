import os
import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# --- Firebase Imports ---
import firebase_admin
from firebase_admin import credentials, firestore

# --- LangChain Imports (Updated for LangChain 1.x) ---
from langchain_core.prompts import PromptTemplate  # <-- UPDATED IMPORT
from langchain.chains import RetrievalQA, LLMChain
from langchain_chroma import Chroma # <-- UPDATED IMPORT
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# --- Configuration ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
USER_ID = "user_ayesha_123" # Simulate a logged-in user

# --- Initialize Firebase ---
try:
    print("🔥 Initializing Firebase...")
    if not firebase_admin._apps: # Prevent re-initialization on reload
        cred = credentials.Certificate("serviceAccountKey.json")
        firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("✅ Firebase initialized successfully.")
except Exception as e:
    print(f"❌ Firebase initialization failed: {e}")
    db = None

# --- Initialize Flask App ---
app = Flask(__name__)
CORS(app)

# --- Global Agent Chains ---
router_chain = None
health_info_chain = None
nutrition_chain = None
action_chain = None
checklist_chain = None
meal_planner_chain = None # NEW: Meal Planner Agent

# --- Tool Definitions ---
def save_symptom(symptom_description: str) -> str:
    """Saves a user's symptom to their health journal in Firestore."""
    print(f"🛠️ Using Tool: save_symptom for user '{USER_ID}'")
    if not db: return "Database is not available."
    try:
        today_str = datetime.now().strftime("%Y-%m-%d")
        symptom_log = {"date": today_str, "description": symptom_description, "timestamp": firestore.SERVER_TIMESTAMP}
        db.collection("users").document(USER_ID).collection("symptoms").add(symptom_log)
        return f"Got it. I've logged the following for you today ({today_str}): '{symptom_description}'."
    except Exception as e:
        print(f"Error saving symptom: {e}")
        return "Sorry, there was an error saving your symptom."

def get_symptom_history() -> str:
    """Retrieves a user's symptom history from Firestore."""
    print(f"🛠️ Using Tool: get_symptom_history for user '{USER_ID}'")
    if not db: return "Database is not available."
    try:
        symptoms_ref = db.collection("users").document(USER_ID).collection("symptoms").order_by("timestamp", direction=firestore.Query.DESCENDING).stream()
        history = [f"- On {doc.get('date')}: {doc.get('description')}" for doc in symptoms_ref]
        if not history: return "No symptoms have been logged yet."
        return "\n".join(history) # Return just the list for prompts
    except Exception as e:
        print(f"Error getting history: {e}")
        return "Could not retrieve symptom history at this time."

# --- Agent Initialization ---
def initialize_agents():
    """Initializes all agent chains."""
    global router_chain, health_info_chain, nutrition_chain, action_chain, checklist_chain, meal_planner_chain
    
    print("🔧 Initializing all agents...")
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.7) 
        llm_router = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.0) 
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        # --- 1. Router Agent (Upgraded with Few-Shot Examples) ---
        router_prompt_template = """You are an expert at routing a user's health query. Based on the user's question or statement, determine which specialist agent is best suited. Respond with only the single word name of the agent.

Here are some examples:
User's Query: "What is PCOS?"
Best Agent: HealthInfoAgent

User's Query: "What foods should I eat to help with cramps?"
Best Agent: NutritionistAgent

User's Query: "Can you give me a sample menu for a day?"
Best Agent: MealPlannerAgent

User's Query: "Please log that I have a headache."
Best Agent: ActionAgent

User's Query: "Show me my history."
Best Agent: ActionAgent

User's Query: "That's worrying, I should see a doctor."
Best Agent: ChecklistAgent

User's Query: "Hi there!"
Best Agent: HealthInfoAgent

---
User's Query: "{question}"
Best Agent:"""
        router_chain = LLMChain(llm=llm_router, prompt=PromptTemplate(template=router_prompt_template, input_variables=["question"]))
        print("✅ Router Agent initialized.")

        # --- 2. Action Agent (Upgraded with Few-Shot Examples) ---
        action_prompt_template = """You are an action-taking agent. Based on the user's request, determine which tool to use and format your response as a <tool_use> block.

Here are some examples:
User's Request: "Can you record that I feel bloated?"
Your Tool Call: <tool_use>
{{
    "tool_name": "save_symptom",
    "parameters": {{ "symptom_description": "Feeling bloated" }}
}}
</tool_use>

User's Request: "What have I logged so far?"
Your Tool Call: <tool_use>
{{
    "tool_name": "get_symptom_history",
    "parameters": {{}}
}}
</tool_use>

---
User's Request: "{question}"
Your Tool Call:"""
        action_chain = LLMChain(llm=llm_router, prompt=PromptTemplate(template=action_prompt_template, input_variables=["question"]))
        print("✅ Action Agent initialized.")

        # --- 3. Checklist Agent ---
        checklist_prompt_template = """You are a helpful assistant that creates a checklist for a doctor's visit based on the user's symptom history.
Here is the user's logged history:
{history}
Your response should be a helpful, formatted checklist with questions to ask a doctor. Start with a reassuring sentence.
"""
        checklist_chain = LLMChain(llm=llm, prompt=PromptTemplate(template=checklist_prompt_template, input_variables=["history"]))
        print("✅ Checklist Agent initialized.")

        # --- 4. Meal Planner Agent (NEW) ---
        meal_planner_prompt_template = """You are Nourish, a creative and helpful AI nutritionist. Your job is to create a sample 1-day meal plan based on the user's health goals and history.
        
Here is the user's logged symptom history for context:
{history}

Here is the user's request:
{question}

Create a simple, sample 1-day (Breakfast, Lunch, Dinner, Snack) meal plan. Explain *why* the food choices are beneficial, connecting them to the user's request or history if possible.
IMPORTANT: State clearly that this is a *sample plan* and not personalized medical advice.
"""
        meal_planner_chain = LLMChain(llm=llm, prompt=PromptTemplate(template=meal_planner_prompt_template, input_variables=["history", "question"]))
        print("✅ Meal Planner Agent initialized.")
        
        # --- 5. & 6. Specialist RAG Agents (FIXED PROMPT) ---
        specialist_prompt_template = """**Persona:** You are {persona}, an empathetic AI assistant.
        **Instructions:** Use the provided context to answer the user's question thoroughly. The user's question may also contain their symptom history for context. Synthesize all this information to provide a helpful, personalized response.
        **Context from Knowledge Base:** {context}
        **User's Full Request (including history):** {question}
        **Your Response:**"""
        specialist_prompt = PromptTemplate(template=specialist_prompt_template, input_variables=["persona", "context", "question"])

        health_vectorstore = Chroma(persist_directory="chroma_db_health", embedding_function=embeddings)
        health_info_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=health_vectorstore.as_retriever(), chain_type_kwargs={"prompt": specialist_prompt.partial(persona="Aya")}, return_source_documents=True)
        print("✅ Health Info Agent (Aya) initialized.")
        
        nutrition_vectorstore = Chroma(persist_directory="chroma_db_nutrition", embedding_function=embeddings)
        nutrition_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=nutrition_vectorstore.as_retriever(), chain_type_kwargs={"prompt": specialist_prompt.partial(persona="Nourish")}, return_source_documents=True)
        print("✅ Nutritionist Agent (Nourish) initialized.")
        
        return True
    except Exception as e:
        print(f"❌ An error occurred during agent initialization: {e}")
        return False

# --- API Endpoint ---
@app.route('/ask', methods=['POST'])
def ask_multi_agent():
    if not all([router_chain, health_info_chain, nutrition_chain, action_chain, checklist_chain, meal_planner_chain]):
        return jsonify({"error": "Agents not initialized."}), 500

    query = request.get_json().get('query')
    if not query: return jsonify({"error": "No query provided."}), 400

    try:
        print(f"\n--- New Request --- \nUser Query: {query}")
        router_result = router_chain.invoke({"question": query})
        chosen_agent = router_result['text'].strip()
        print(f"🚦 Router decided: -> {chosen_agent}")

        final_answer = ""
        sources = []
        
        symptom_history = get_symptom_history()

        if chosen_agent == "ActionAgent":
            action_result = action_chain.invoke({"question": query})
            tool_call_str = action_result['text']
            if "<tool_use>" in tool_call_str:
                tool_block_str = tool_call_str.split("<tool_use>")[1].split("</tool_use>")[0].strip()
                tool_data = json.loads(tool_block_str)
                tool_name = tool_data.get("tool_name")
                params = tool_data.get("parameters", {})
                
                if tool_name == "save_symptom":
                    final_answer = save_symptom(params.get("symptom_description", ""))
                elif tool_name == "get_symptom_history":
                    history = get_symptom_history()
                    final_answer = f"Of course, here is the history I have for you:\n\n{history}"
            else:
                final_answer = "I couldn't understand that action. Could you try rephrasing? For example, say 'log my headache'."
        
        elif chosen_agent == "ChecklistAgent":
            checklist_result = checklist_chain.invoke({"history": symptom_history})
            final_answer = checklist_result['text']

        elif chosen_agent == "MealPlannerAgent":
            meal_plan_result = meal_planner_chain.invoke({"history": symptom_history, "question": query})
            final_answer = meal_plan_result['text']

        else: # It's an informational agent (Health or Nutrition RAG)
            # ** THIS IS THE FIX **
            # We combine the history and query into ONE input for the specialist.
            full_query = f"Here is my symptom history for context:\n---\n{symptom_history}\n---\n\nMy current question is: {query}"
            
            chain_to_use = nutrition_chain if chosen_agent == "NutritionistAgent" else health_info_chain
            
            result = chain_to_use.invoke({"query": full_query})
            final_answer = result["result"]
            sources = [doc.metadata.get('source', 'Unknown') for doc in result["source_documents"]]
        
        response = {"answer": final_answer, "sources": sources}
        return jsonify(response)

    except Exception as e:
        print(f"❌ An error occurred while processing the query: {e}")
        return jsonify({"error": "An error occurred while processing your request."}), 500

# --- Main Execution ---
if __name__ == '__main__':
    if GOOGLE_API_KEY and db:
        if initialize_agents():
            print("🚀 Starting Hybrid Multi-Agent Flask server...")
            app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("❌ Server not started. Check GOOGLE_API_KEY and Firebase initialization.")