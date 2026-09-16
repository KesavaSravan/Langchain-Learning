from langchain_groq import ChatGroq
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain.tools import tool
import os
from dotenv import load_dotenv

load_dotenv()

# Mock customer database
CUSTOMERS = {
    "CUST001": {"name": "Alice", "email": "alice@example.com", "orders": 3},
    "CUST002": {"name": "Bob", "email": "bob@example.com", "orders": 1},
}

# Mock order database
ORDERS = {
    "ORD001": {"customer": "CUST001", "status": "shipped", "total": 149.99},
    "ORD002": {"customer": "CUST001", "status": "delivered", "total": 89.99},
    "ORD003": {"customer": "CUST002", "status": "processing", "total": 199.99},
}

@tool
def lookup_customer(customer_id: str) -> str:
    """Look up customer information. Input: customer ID like CUST001"""
    customer = CUSTOMERS.get(customer_id)
    if customer:
        return f"Customer: {customer['name']}, Email: {customer['email']}, Total orders: {customer['orders']}"
    return "Customer not found"

@tool
def lookup_order(order_id: str) -> str:
    """Look up order status. Input: order ID like ORD001"""
    order = ORDERS.get(order_id)
    if order:
        return f"Order {order_id}: Status={order['status']}, Total=${order['total']}"
    return "Order not found"

@tool
def calculate_refund(input_text: str) -> str:
    """
    Calculate refund amount.
    Input format: amount,percentage
    Example: 149.99,20
    """
    try:
        amount, percentage = map(float, input_text.split(","))
        refund = amount * (percentage / 100)
        return f"Refund amount: ${refund:.2f}"
    except Exception:
        return "Invalid input. Use format: amount,percentage"

tools = [lookup_customer, lookup_order, calculate_refund]

llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0.3)

react_prompt = PromptTemplate.from_template("""
You are a customer service agent. Be helpful and professional.

You have access to the following tools:
{tools}

Use this format:

Question: the input question
Thought: think about what to do
Action: the tool to use (must be one of [{tool_names}])
Action Input: the input to the tool
Observation: the result of the tool
... (repeat Thought/Action/Observation as needed)
Thought: I now know the final answer
Final Answer: the final answer to the question

Question: {input}

{agent_scratchpad}
""")

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Customer queries
print("🏢 Customer Service Agent\n")
print("="*60)

queries = [
    "Tell me about customer CUST001",
    "What's the status of order ORD003?",
    "A customer wants a 20% refund on a $149.99 order. How much should we refund?"
]

for query in queries:
    print(f"\n❓ {query}")
    result = agent_executor.invoke({"input": query})
    print(f"💬 {result['output']}\n")
    print("-"*60)