#LFCPEREIRA - UFPE - 07/Maio/2025
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        # Mostrar os pesos e vies iniciais
        print(f'W1: {self.W1}, b1: {self.b1}')
        
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1) # Função de ativação
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.z2 # Saída linear
        return self.a2
    
    def backward(self, X, y, output, learning_rate): #Backpropagation
        self.error = output - y
        delta2 = self.error
        dW2 = np.dot(self.a1.T, delta2)
        db2 = np.sum(delta2, axis=0, keepdims=True)
        
        delta1 = np.dot(delta2, self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = np.dot(X.T, delta1)
        db1 = np.sum(delta1, axis=0)
        
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
    
    def train(self, X, y, epochs, learning_rate):
        self.loss_history = []
        self.epoch_history = []
        
        # Configuração da figura para animação
        plt.figure(figsize=(14, 7))
        
        for i in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output, learning_rate)
            
            if i % 2000 == 0 or i == epochs - 1:
                loss = np.mean(np.square(y - output))
                self.loss_history.append(loss)
                self.epoch_history.append(i)
                
                # Plotar a cada 2000 épocas
                self.plot_progress(X, y, i, loss)
        # Mostrar os pesos e vies finais
        print(f'W1: {self.W1}, b1: {self.b1}')

        # Mostrar a animação final
        plt.tight_layout()
        plt.show()
        

    def plot_progress(self, X, y, epoch, loss):
        plt.clf()
        
        # Dados para a curva de predição
        X_plot = np.linspace(-1.0, 1.0, 100).reshape(-1, 1)
        y_plot = yx(X_plot)
        y_pred = self.forward(X_plot)
        
        # Subplot 1: Interpolação
        plt.subplot(1, 2, 1)
        plt.scatter(X, y, c='g', s=20, label='Dados de Treino')
        plt.plot(X_plot, y_pred, 'r-', label='Previsão da Rede Neural', linewidth=3)
        ##plt.scatter(X, y, c='g', s=20, label='Data set')
        ##plt.plot(X_plot, y_pred, 'r-', label='NN preditcion', linewidth=3)
        ##plt.plot(X_plot, y_plot, 'b-', label='Potencial LJ Real')
        plt.title(f'Interpolação (Época {epoch})')
        ##plt.title(f'Interpolation (Epoch {epoch})')
        plt.xlabel('x')
        plt.ylabel('$y(x)=x^2$')
        plt.legend()
        plt.grid(True)
        ##plt.ylim(-11, 1.5)
        ##plt.xlim(0.90, 2.1)
        
        # Subplot 2: Função Loss
        plt.subplot(1, 2, 2)
        plt.plot(self.epoch_history, self.loss_history, 'g-')
        plt.scatter(epoch, loss, c='r', s=50)
        plt.title('Função de perda (MSE)')
        plt.xlabel('Época')
        plt.ylabel('Erro quadrático médio (MSE)')
        ##plt.title('Loss function (MSE)')
        ##plt.xlabel('Epoch')
        ##plt.ylabel('Mean Squared Error (MSE)')
        plt.grid(True)
        plt.yscale('log')
        #plt.ylim(1e-2, 10) 

        plt.suptitle(f'Época: {epoch}, Erro quadrático médio: {loss:.4f}, W1: {self.W1}')
        #plt.suptitle(f'Epoch: {epoch}, Mean Squared Error: {loss:.6f}, W1: {self.W1}')
        plt.draw()
        plt.pause(0.2) #Delay para animação

# Definir a função y=x*x
yx = lambda X: X**2  #Lambda function
rate=0.0025 #Taxa de aprendizado para x**2
#yx = lambda X: X**3  #Lambda function
#rate=0.01 #Taxa de aprendizado para x**3
##yx = lambda X: X**(1.618)  #Lambda function
##rate=0.0005 #Taxa de aprendizado para x**3

# Gerar dados de treinamento (função y=x^2)
X_train = np.linspace(-1.0, 1.0, 200).reshape(-1, 1)
y_train = yx(X_train)  + np.random.normal(0,0.05,(200,1)) ##np.random.randn(100,1)

# Criar e treinar a rede neural
nn = NeuralNetwork(input_size=1, hidden_size=5, output_size=1)
nn.train(X_train, y_train, epochs=100000, learning_rate=rate) 
