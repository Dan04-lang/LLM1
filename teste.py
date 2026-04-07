# ================================
# IMPORTAÇÕES
# ================================

# Manipulação de variáveis de ambiente
import os

# Interface web
import streamlit as st

# Prompt e histórico de conversa (LangChain)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage, HumanMessage

# Modelo LLM via Groq
from langchain_groq import ChatGroq


# ================================
# CONFIGURAÇÃO DA PÁGINA
# ================================

st.set_page_config(
    page_title="Assistente de Engenharia de Dados",
    page_icon="🧠",
    layout="wide"
)


# ================================
# SIDEBAR (CONFIGURAÇÕES)
# ================================

with st.sidebar:
    st.header("⚙️ Configurações")

    # Campo para API Key
    api_key = st.text_input(
        "Informe sua GROQ API Key",
        type="password"
    )

    st.divider()

    st.subheader("📌 Sobre o Assistente")
    st.write("""
    Este assistente ajuda a **entender conceitos de Engenharia e Análise de Dados**,
    com foco em **Databricks, Spark e pipelines de dados**.
    """)

    st.info(
        "Este é um assistente educacional. "
        "Sempre valide informações críticas em documentação oficial."
    )


# ================================
# TÍTULOS PRINCIPAIS
# ================================

st.title("🧠 Assistente de Engenharia de Dados")
st.subheader("Foco em Databricks, Spark e Análise de Dados")
st.caption("Modelo: openai/gpt-oss-20b via Groq + LangChain")


# ================================
# VALIDAÇÃO DA API KEY
# ================================

if not api_key:
    st.warning("Informe sua GROQ API Key na barra lateral para continuar.")
    st.stop()

# Define a variável de ambiente usada pelo Groq
os.environ["GROQ_API_KEY"] = api_key


# ================================
# INICIALIZA O MODELO LLM
# ================================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_tokens=1024
)


# ================================
# PROMPT DO SISTEMA (O CÉREBRO)
# ================================

system_prompt = """
Você é um assistente educacional especializado em Engenharia de Dados
e Análise de Dados, com foco em Databricks e Apache Spark.

Explique os conceitos de forma:
- Clara
- Didática
- Progressiva

Evite jargões sem explicação.
Quando usar termos técnicos, explique com exemplos simples.

Estruture sempre a resposta em:
1) Conceito
2) Exemplo prático
3) Erros comuns
4) Boas práticas
5) O que estudar a seguir

Não execute código.
Não assuma ambiente de produção real.
"""


prompt_template = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Pergunta: {question}")
    ]
)


# ================================
# HISTÓRICO DE CONVERSA
# ================================

if "history" not in st.session_state:
    st.session_state.history = []


# ================================
# LAYOUT PRINCIPAL
# ================================

col1, col2 = st.columns([2, 1])

with col1:
    with st.form("form_question"):
        question = st.text_area(
            "Digite sua pergunta sobre Engenharia ou Análise de Dados:",
            height=140,
            placeholder="Ex: O que é a arquitetura Bronze, Silver e Gold no Databricks?"
        )

        submit = st.form_submit_button("Enviar pergunta")


with col2:
    st.markdown("### 📚 Exemplos de perguntas")
    st.markdown("""
    - O que é Delta Lake?
    - Diferença entre Data Engineer e Data Analyst
    - Por que Spark é distribuído?
    - O que causa lentidão em pipelines?
    - O que estudar para trabalhar com Databricks?
    """)


# ================================
# PROCESSAMENTO DA PERGUNTA
# ================================

if submit and question.strip():

    # Monta o prompt com histórico
    messages = prompt_template.invoke(
        {
            "history": st.session_state.history,
            "question": question
        }
    )

    # Chamada ao modelo
    response = llm.invoke(messages.to_messages())

    # Atualiza histórico
    st.session_state.history.extend(
        [
            HumanMessage(content=question),
            response
        ]
    )

    # Exibe resposta
    st.markdown("### 🧠 Resposta do Assistente")
    st.write(response.content)

