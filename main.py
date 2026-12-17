from tensorflow.keras.datasets import mnist
import numpy as np
def load_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    print("training images:", x_train.shape)
    print("training labels:", y_train.shape)
    print("testing images:", x_test.shape)
    print("testing labels:", y_test.shape)
    print("first image label:", y_train[0])
    return x_train, y_train, x_test, y_test

x_train, y_train, x_test, y_test = load_data()

def preprocess_data(x_train, x_test):
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)
    return x_train, x_test

x_train, x_test = preprocess_data(x_train, x_test)
print("training shape after preprocessing:", x_train.shape)
print("testing shape after preprocessing:", x_test.shape)



def split_data(x_train, y_train):
    np.random.seed(42)
    indices = np.random.permutation(len(x_train))
    x_train = x_train[indices]
    y_train = y_train[indices]
    split = int(0.8 * len(x_train))
    x_val = x_train[split:]
    y_val = y_train[split:]
    x_train = x_train[:split]
    y_train = y_train[:split]
    return x_train, y_train, x_val, y_val

x_train, y_train, x_val, y_val = split_data(x_train, y_train)
print("Training data:", x_train.shape)
print("Training labels:", y_train.shape)
print("Validation data:", x_val.shape)
print("Validation labels:", y_val.shape)
print("Testing data:", x_test.shape)
print("Testing labels:", y_test.shape)


def one_hot_encode(y):
    encoded = np.zeros((len(y), 10))
    for i in range(len(y)):
        encoded[i][y[i]] = 1
    return encoded

y_train_encoded = one_hot_encode(y_train)
y_val_encoded = one_hot_encode(y_val)
y_test_encoded = one_hot_encode(y_test)
print("Training labels:", y_train_encoded.shape)
print("Validation labels:", y_val_encoded.shape)
print("Testing labels:", y_test_encoded.shape)

def initialize_parameters(layersizes,activation):
    weights = []
    biases = []
    for i in range(len(layersizes)-1):
        n_in=layersizes[i]
        n_out=layersizes[i+1]
        if activation.lower()=="relu"and i<len(layersizes)-2:
            w=np.random.randn(n_in,n_out)*np.sqrt(2/n_in)
        else:
            w=np.random.randn(n_in,n_out)*np.sqrt(2/(n_in+n_out))

        b=np.zeros((1,n_out))
        weights.append(w)
        biases.append(b)
    return weights, biases


def sigmoid(z):
    return 1/(1+np.exp(-z))

def relu(z):
    return np.maximum(0,z)

def sigmoid_derivative(z):
    s=sigmoid(z)
    return s*(1-s)

def relu_derivative(z):
    return (z>0).astype(float)

def forward(x, weights, biases, activation):
    Zvalues=[]
    Avalues=[x]
    A=x
    number_of_layers=len(weights)
    for i in range(number_of_layers):
        Z=np.dot(A,weights[i])+biases[i]
        Zvalues.append(Z)
        if i<number_of_layers-1:
            if activation.lower()=="sigmoid":
                A=sigmoid(Z)
            elif activation.lower()=="relu":
                A=relu(Z)
        else:
            A=Z
        Avalues.append(A)
    cache={"Z":Zvalues,"A":Avalues}
    return A,cache


##lojys code


def softmax(z):
    exp_z=np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z/np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    y_pred=np.clip(y_pred, 1e-12, 1-1e-12)
    loss=-np.sum(y_true*np.log(y_pred), axis=1)
    return np.mean(loss)

