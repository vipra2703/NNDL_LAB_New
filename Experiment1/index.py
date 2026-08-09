import numpy as np
import matplotlib.pyplot as plt
x=np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1],
])
y=np.array([0,0,0,1])
w1=np.random.rand()
w2=np.random.rand()
b=np.zeros(1)
lr=0.1
epochs=10
def step_function(z):
    if z>=0:
        return 1
    else:
        return 0
for epoch in range(epochs):
    for i in range(len(x)):
        z=w1*x[i][0]+w2*x[i][1]+b
        y_pred=step_function(z)
        
        error=y[i]-y_pred
        
        w1+=lr*error*x[i][0]
        w2+=lr*error*x[i][1]
        b+=lr*error
print("Weight 1:",w1)
print("Weight 2:",w2)
print("Bais :",b)



w=np.array([w1,w2])
for i in range(len(x)):
    if y[i]==0:
        plt.scatter(x[i][0],x[i][1],color='red',s=100)
    else:
        plt.scatter(x[i][0],x[i][1],color='green',s=100)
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
plt.title("Decision Boundary")
plt.grid(True)
plt.legend()
plt.show()