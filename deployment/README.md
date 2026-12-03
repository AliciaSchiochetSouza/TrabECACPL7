# ECAC - Aplicação de reconhecimento de emoções musicais

## Requisitos

- Python e dependências listadas no `requirements.txt` da raiz do projeto.
- Pipeline treinado em `dataset/build/MERGE_ECAC/features/sec14_final_pipeline.joblib`.
- Acesso aos modelos AST, MiniLM e ResNet-18 para processar músicas novas.

## Instalação

Execute os comandos a partir da raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Executar a aplicação

```powershell
python -m streamlit run deployment/app.py
```

Acesse `http://localhost:8501` no navegador.

## Funcionalidades

### Nova música

A interface recebe arquivos de áudio (`.mp3` ou `.wav`), letra (`.txt`) e capa (`.jpg` ou `.png`).

O sistema extrai embeddings AST, MiniLM e ResNet-18 e aplica o pipeline final treinado, retornando o quadrante emocional previsto e os votos ponderados do kNN.

Título e artista são utilizados apenas como informações descritivas.

Modalidades ausentes são tratadas pela imputação com parâmetros aprendidos no treinamento.

### Validação

Na aba `Validação: 10 músicas do teste`, clique em `Verificar as primeiras 10 músicas do teste`.

O teste realizado em 02/12/2026 confirmou:

- 10 de 10 previsões idênticas às da seção 14.
- Diferença máxima nas probabilidades: aproximadamente 2,22e-16.

## Observações

- O pipeline usa 1.664 características: AST (768), MiniLM (384) e ResNet (512).
- Os modelos de extração podem exigir download no primeiro uso.
- A confiança exibida corresponde aos votos ponderados do kNN e não representa uma probabilidade necessariamente calibrada.
- Para reproduzir o treinamento completo, consulte o notebook `dataset/build/MERGE_ECAC/Trabalho_ECAC (2).ipynb`.
