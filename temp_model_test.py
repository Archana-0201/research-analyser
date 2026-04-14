from transformers import pipeline

p = pipeline('text-generation', model='google/flan-t5-small', return_full_text=False)
prompt = (
    'You are an expert research novelty analyst.\n'
    'Compare the idea to the papers below and answer only in this exact format:\n'
    'Novelty Score: <number>\n'
    'Overlap: <short>\n'
    'Unique Aspects: <short>\n'
    'Explanation: <short>\n\n'
    'Idea: A neural network model for automatically summarizing scientific papers by extracting key methods, contributions, and citation context from multi-modal PDF inputs.\n\n'
    'Papers:\n'
    'Title: CiteSum...\nSummary: Scientific extreme summarization ...\n'
    'Begin answer now.'
)
print('prompt length', len(prompt))
out = p(prompt, max_new_tokens=180, do_sample=False, temperature=0.3)
print(out)
