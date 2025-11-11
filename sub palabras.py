from tokenizers import Tokenizer #Clase principal para crear y usar el Token
from tokenizers.models import BPE #Importar el token BPE
from tokenizers.trainers import BpeTrainer #Entrenador de vocabulario
from tokenizers.pre_tokenizers import WhitespaceSplit #Divide el texto por espacios
from tokenizers.decoders import BPEDecoder #Roconstruye el texto poe medio del token

Entrenamiento = [
    "ingeniería ingeniería ingeniero ingeniosa",
    "sistemas sistemático sistematización sistemático",
    "computación computador computadora computacional",
    "La ingeniería de sistemas analiza los procesos informáticos.",
    "La computación moderna utiliza programación avanzada.",
    "El software de ingeniería requiere diseño y optimización.",
    "Computación y sistemas están relacionados con la tecnología.",
]

# Guardar el entrenamiento
with open("entrenamiento.txt", "w", encoding="utf-8") as f:
    for line in Entrenamiento:
        f.write(line + "\n")

# Crear el modelo
tokenizer = Tokenizer(BPE())

# Dividir por espacios
tokenizer.pre_tokenizer = WhitespaceSplit()
tokenizer.decoder = BPEDecoder()

# Reducir vocabulario para fragmentar el texto
trainer = BpeTrainer(vocab_size=50, min_frequency=1, show_progress=True)
tokenizer.train(["entrenamiento.txt"], trainer)

#Funcionamiento
texto = "ingeniería de sistemas y computación"
tokens = tokenizer.encode(texto)

print("\nTOKENIZACIÓN")
print("Texto original:", texto)
print("Token generado:", tokens.tokens)
print("IDs:", tokens.ids)

# Reconstruor
texto_decodificado = tokenizer.decode(tokens.ids)
print("\nTexto reconstruido:", texto_decodificado)
