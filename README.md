\# LangChain Output Parsers (Structured \& Pydantic)



This repository demonstrates how to use \*\*LangChain Output Parsers\*\* with

\*\*HuggingFace models\*\*, including:



\- `StructuredOutputParser`

\- `PydanticOutputParser` (recommended for production)



---



\## 🔧 Technologies Used



\- Python 3.10+

\- LangChain

\- HuggingFace Hub

\- Pydantic

\- dotenv



---



\## 📌 Topics Covered



\### 1️⃣ StructuredOutputParser

\- Forces LLMs to return structured JSON

\- Uses `ResponseSchema`

\- Best for simple structured outputs



\### 2️⃣ PydanticOutputParser

\- Strong schema validation

\- Type safety

\- Enforces constraints (e.g. `age > 18`)

\- Best for real-world applications



---



\## 🚀 Example: PydanticOutputParser



```python

from langchain\_core.output\_parsers import PydanticOutputParser

from pydantic import BaseModel, Field



class Person(BaseModel):

&nbsp;   name: str

&nbsp;   age: int = Field(gt=18)

&nbsp;   city: str



