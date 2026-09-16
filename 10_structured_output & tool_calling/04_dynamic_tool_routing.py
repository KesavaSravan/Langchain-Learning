"""
Module 10: Structured Output & Tool Calling - Script 04: Dynamic Tool Routing
Demonstrates a reusable programmatic loop for executing arbitrary tool calling workflows.
"""

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from typing import List
import os
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()
console = Console()

@tool
def get_user_account_balance(user_id: str) -> str:
    """Check the checking and savings balance for a user ID."""
    accounts = {
        "USR_101": "Checking: $4,250.00 | Savings: $18,900.00",
        "USR_102": "Checking: $120.50 | Savings: $500.00"
    }
    return accounts.get(user_id, "User not found.")

@tool
def check_transfer_fee(amount: float, transfer_type: str) -> str:
    """Calculate wire transfer or instant transfer fees."""
    if transfer_type.lower() == "instant":
        fee = min(max(amount * 0.015, 1.50), 15.00)
        return f"Instant transfer fee for ${amount:.2f} is ${fee:.2f}"
    return f"Standard ACH transfer for ${amount:.2f} is FREE (0.00 USD, 1-3 business days)."

tools = [get_user_account_balance, check_transfer_fee]
tool_map = {t.name: t for t in tools}

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0).bind_tools(tools)

def run_tool_calling_conversation(user_prompt: str):
    console.print(f"\n[bold yellow]User Prompt:[/bold yellow] {user_prompt}")
    messages = [HumanMessage(content=user_prompt)]
    
    # Run multi-turn loop until model returns a direct text response without tool calls
    max_steps = 5
    for step in range(max_steps):
        response: AIMessage = llm.invoke(messages)
        messages.append(response)
        
        if not response.tool_calls:
            # Model is finished reasoning
            console.print(f"[bold green]Assistant:[/bold green] {response.content}")
            break
            
        console.print(f"[cyan]Step {step + 1}: LLM requested {len(response.tool_calls)} tool call(s)[/cyan]")
        for call in response.tool_calls:
            tool_name = call["name"]
            tool_args = call["args"]
            console.print(f"  ⚡ Calling [bold]{tool_name}[/bold] with args: {tool_args}")
            
            tool_to_exec = tool_map.get(tool_name)
            if tool_to_exec:
                output = tool_to_exec.invoke(tool_args)
            else:
                output = f"Error: Tool '{tool_name}' does not exist."
                
            messages.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

run_tool_calling_conversation("Hi, can you check account balance for USR_101 and see what the fee is for an instant transfer of $1000?")
run_tool_calling_conversation("What are the capital cities of France and Germany?")
