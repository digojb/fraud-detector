# %%
import pandas as pd

df = pd.read_csv(r"C:\Users\diogojb\Desktop\Detecçao de Fraude\creditcard.csv")
df.info()
# %%

#contagem de valores nulos
print(df.isnull().sum().max())

# %%
# %%
#Verificar o desbalanceamento da classe alvo (target)
print(df['Class'].value_counts())

#porcentagem
print(df['Class'].value_counts(normalize=True) * 100)
# %%
# %%
from sklearn.model_selection import train_test_split

#divisao de treino e teste
#aqui separamos as features e o target
X = df.drop('Class', axis=1) #remove o target e pega as features
y = df['Class'] #pega o target

#Divisao 80% treino e 20% teste
#Random state garante que sempre que rodar o codigo a divisao sera a mesma
#Stratify garante a divisao proporcional das classes
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Tamanho de X_train: {X_train.shape}")
print(f"Tamanho de X_test: {X_test.shape}")

#verificar proporção das classes no treino e teste
print("\nProporção de fraudes no Treino:")
print(y_train.value_counts(normalize=True))

print("\nProporção de fraudes no Teste:")
print(y_test.value_counts(normalize=True))

# %%
