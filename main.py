import pandas as pd

from model import MLPClassifier

def main():

    df = pd.read_csv('xor.csv').set_index('Index')
    X = df.iloc[:, 0:-1].values
    Y = df.iloc[:, -1].values
    
    model = MLPClassifier(
        activation="logistic",
        batch_size=4,
        learning_rate=0.7,
        max_iter=10000,
        hidden_layer_sizes=(2, 2),
        seed=42,
    )

    model.fit(train_data=(X, Y), valid_data=(X, Y))

if __name__ == "__main__":
    main()