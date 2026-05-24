import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


class ChatRequest(BaseModel):
    message: str
    model: str = "openai/gpt-oss-20b"

app = FastAPI(title="Groq Chatbot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
    allow_credentials=True
)


async def get_bot_response(user_message: str, model_name: str) -> str:

    try:
        response = client.responses.create(
            input=user_message,  
            model=model_name,    
        )
        
        # Pull text contents out safely
        output_text = getattr(response, "output_text", None)
        if not output_text:
            raise ValueError("Upstream payload execution missing output_text data field mappings.")
            
        return str(output_text)

    except Exception as e:
        
        raise HTTPException(status_code=500, detail=f"Groq Integration Error: {str(e)}")


@app.post('/chat')
async def chat(request: ChatRequest):
    
    reply = await get_bot_response(request.message, request.model)
    return {'reply': reply}

