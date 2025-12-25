from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# HuggingFace model
llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.2,
    max_new_tokens=300
)

model = ChatHuggingFace(llm=llm)

# Prompt 1: Write report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"]
)

# Prompt 2: Summarize report
template2 = PromptTemplate(
    template="Write a summary of the following text:\n{text}",
    input_variables=["text"]
)

# Step 1: Generate report
prompt1 = template1.invoke({"topic": "black hole"})
result = model.invoke(prompt1)

# Step 2: Summarize report
prompt2 = template2.invoke({"text": result.content})
result1 = model.invoke(prompt2)

# Output
print("----- REPORT -----")
print(result.content)

print("\n----- SUMMARY -----")
print(result1.content)
