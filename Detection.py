import asyncio
import pandas as pd
from uqlm import BlackBoxUQ
from uqlm.utils import load_example_dataset, math_postprocessor
from langchain_mistralai import ChatMistralAI

# --------------------- CONFIG MISTRAL ---------------------
MISTRAL_API_KEY = "kdIi9BxBgtnomYfm2klWKnyp2wbG9KmA"
# -----------------------------------------------------------

async def main():
    # Charger dataset exemple (SVAMP)
    svamp = load_example_dataset("svamp", n=5)
    print('-------------------------------- Questions --------------------------------')
    for q in svamp['question']:
        print(q)
    print('---------------------------------------------------------------------------')

    # Instructions mathématiques
    MATH_INSTRUCTION = "When you solve this math problem only return the answer with no additional text.\n"
    prompts = [MATH_INSTRUCTION + q for q in svamp.question]

    # Initialiser modèle Mistral
    llm = ChatMistralAI(
        model="mistral-medium",   # Modèle valide pour Mistral
        api_key=MISTRAL_API_KEY,
        temperature=0
    )

    # BlackBoxUQ avec Mistral
    bbuq = BlackBoxUQ(llm=llm)

    # Générer réponses et scores de confiance
    results = await bbuq.generate_and_score(prompts)

    # Convertir en DataFrame
    df = results.to_df()

    # Nettoyage des réponses (post-processing)
    if "response" in df.columns:
        df['processed_output'] = df['response'].apply(math_postprocessor)
    elif "generation" in df.columns:
        df['processed_output'] = df['generation'].apply(math_postprocessor)

    # Affichage clair (sans incertitude)
    print("\n===================== Résultats =====================")
    for i, row in df.iterrows():
        question = svamp['question'][i]
        gold = svamp['answer'][i]
        response = row.get('processed_output', row.get('response', 'N/A'))

        print(f"\n🔹 Question {i+1}: {question}")
        print(f"   ➤ Réponse modèle : {response}")
        print(f"   ✅ Réponse attendue : {gold}")
        print("---------------------------------------------------")

    # Si tu veux voir les scores de confiance (optionnel)
    if 'uncertainty' in df.columns:
        print("\n📊 Scores de confiance (uncertainty quantification) :")
        print(df['uncertainty'])

if __name__ == "__main__":
    asyncio.run(main())
