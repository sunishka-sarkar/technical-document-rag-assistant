from src.ragchain import generate_answer

question = input("Ask a question: ")

answer = generate_answer(question)

print("\nAnswer:\n")
print(answer)