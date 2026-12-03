import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from fastapi import FastAPI, Body, HTTPException

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

client = genai.Client(api_key=api_key)

def read_bytes(file_path: str) -> bytes:
    return Path(file_path).read_bytes()

class ResumeModel(BaseModel):
    titulo: str = Field(description="Título do conteúdo")
    disciplina: str = Field(description="Disciplina do conteúdo")
    dificuldade: str = Field(description="Dificuldade do conteúdo, entre iniciante, intermediário ou")
    resumo: str = Field(description="Resumo do conteúdo didático dentro do PDF")


class QuestionItem(BaseModel):
    numero_questao: str = Field(description="Número da questão de '1' a '5'")
    enunciado: str = Field(description="Pergunta objetiva baseada apenas no material")
    alternativa: list[str] = Field(
        min_length=4,
        max_length=4,
        description="Exatamente 4 alternativas distintas",
    )
    indice_correta: str = Field(
        description="Índice ('1' a '4') da alternativa correta na lista 'alternativa'"
    )


class QuizModel(BaseModel):
    questoes: list[QuestionItem] = Field(
        min_length=5,
        max_length=5,
        description="Lista com exatamente 5 questões em ordem crescente de dificuldade",
    )


configRes = types.GenerateContentConfig(
    response_mime_type="application/json",
    response_schema=ResumeModel,
    thinking_config=types.ThinkingConfig(thinking_level="medium"),
)

configQues = types.GenerateContentConfig(
    system_instruction="Use only facts from the provided data.",
    response_mime_type="application/json",
    response_schema=QuizModel,
    thinking_config=types.ThinkingConfig(thinking_level="low"),
)

app = FastAPI()

@app.get("/")
def home():
    return "Deu tudo certo!"

@app.post("/api/processar_pdf")
def processar_pdf(pdf_bytes: bytes = Body(..., media_type="application/pdf")):
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="PDF vazio.")

    pdf = types.Part.from_bytes(
        data=pdf_bytes,
        mime_type="application/pdf",
    )
    
    contentResume = [
    pdf,
    """Resuma o conteúdo didático dentro do PDF:
    1. Leia todo o conteúdo.
    2. Selecione um assunto didático a ser tratado.
    3. Resuma somente o conteúdo do assunto escolhido, mín. 5000 caracteres.
    4. Crie uma explicação sobre o assunto, mín. 2000 caracteres.
    5. Crie um exemplo para o assunto, mín. 2000 caracteres.
    Utilize parágrafo para o resumo e bullet points para a explicação e exemplo.
    Não dê contexto sobre o livro do qual o PDF se trata.
    Inicie diretamente pelo resumo do conteúdo.
    Retorne apenas o resumo, a explicação e o exemplo.""",]
    
    resume = client.models.generate_content(
    model=model_name,
    contents=contentResume,
    config=configRes,)
    
    resume_obj: ResumeModel | None = resume.parsed
    if resume_obj is None:
        raise HTTPException(
            status_code=502,
            detail="Falha ao estruturar o resumo a partir do modelo.",
        )
    
    prompt_questoes = f"""Você é um elaborador de questões educacionais.
    Baseie-se exclusivamente no conteúdo abaixo:
    {resume_obj.resumo}
    Regras:
    1. Elabore exatamente 5 questões numeradas de "1" a "5".
    2. Cada questão deve ter um enunciado objetivo sobre um conceito ou fato presente no material fornecido.
    3. Apresente exatamente 4 alternativas distintas na lista "alternativa" de cada questão.
    4. Apenas 1 alternativa deve estar correta; as outras 3 devem ser incorretas, porém plausíveis com base no tema.
    5. Varie a posição da alternativa correta ("1", "2", "3" e "4") entre as questões (não deixe sempre no mesmo índice).
    6. Não invente nenhum fato, dado, fórmula, definição ou contexto fora do conteúdo fornecido.
    7. Não repita questões.
    8. Aumente a dificuldade progressivamente da questão "1" (mais simples) até a questão "5" (mais avançada).
    9. Não adicione quebras de linha ("\\n") dentro dos campos de texto."""
    
    response_questoes = client.models.generate_content(
    model=model_name,
    contents=prompt_questoes,
    config=configQues,)

    quiz_obj: QuizModel | None = response_questoes.parsed
    if quiz_obj is None:
        raise HTTPException(
            status_code=502,
            detail="Falha ao estruturar as questões a partir do modelo.",
        )

    return {
        "resumo": resume_obj.model_dump(),
        "questoes": [q.model_dump() for q in quiz_obj.questoes],
    }
