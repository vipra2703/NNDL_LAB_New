import numpy as np  
import matplotlib.pyplot as plt
class Perceptrone:
    def __init__(self,input_size,lr=0.1,epochs=10)->None:
        self.w=np.random.rand(input_size)
        self.b=0.0
        self.lr=lr
        self.epochs=epochs
        
    def step_function(self,z)->int:
        if z>0:
            return 1
        return 0
    
    def forward(self,x)->int:
        a=np.dot(x,self.w)+self.b
        return self.step_function(a)
    
    def fit(self,x,y)->None:
        for epoch in range(self.epochs):
            for i in range(len(x)):
                y_pred=self.forward(x[i])
                
                error=y[i]-y_pred
                self.w+=self.lr*error*x[i]
                self.b+=self.lr*error
# --- Training data (AND gate) ---
x = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])
perceptrone = Perceptrone(2,0.1,10)
perceptrone.fit(x,y)

plt.figure(figsize=(6,6))
for i in range(len(x)):
    if y[i]==0:
        plt.scatter(x[i][0],x[i][1],color='red',s=100,label="class 0" if i==0 else"")
    else:
        plt.scatter(x[i][0],x[i][1],color='green',s=100,label="class 1" if i==3 else"")
           
#Extract weights
w=perceptrone.w
b=perceptrone.b           
# Decision Boundary = w0*x1+w1*x2+b=0

x_vals=np.array([-0.5,1.5])

if w[1]!=0:
    y_vals=-(w[0]*x_vals+b)/w[1]
    plt.plot(x_vals,y_vals,"b-",label="Decision Boundary")
else:
    plt.plot(x=-b/w[0],color="blue",label="Decision Boundary")

plt.xlim(-0.5,1.5)
plt.ylim(0,1.5)
plt.xlabel("x1")                    
plt.ylabel("y1")
plt.title("Perceptrone Decision Boundary")
plt.grid(True)
plt.legend()
plt.show()