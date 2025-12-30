def greet(name):
    return f"Hello, {name}!"

print("Hello, AI World!")

try:
    name = input("Your name? ")
    print(f"Hi, {name}!")

    num = int(input("Enter a number: "))
    print(f"You entered {num}.")
except:
    print("Oops! That's not a valid number—try again next time.")

for i in range(3):
    print(greet("Friend"))

def add(a, b):
    print(f"The sum is {a + b}")

# Example usage:
add(2, 3)
