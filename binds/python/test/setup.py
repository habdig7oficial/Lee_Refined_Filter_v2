import filter


p, num = filter.SUB_WINDOW_RAW[0]

print(f"{num}")

for i in range(0, num):
    print(p[i], end=", ")
    print((-p[i][0], -p[i][1]), end=", ")

print("\n\n\n")

p, num = filter.SUB_WINDOW_RAW[1]
print(f"{num}")
for i in range(0, num):
    print(p[i], end=", ")
    print((-p[i][0], -p[i][1]), end=", ")


#for i in range(0, num):
 #   print((p[i][1], p[i][0] + 1), end=", ")
 #   print((-p[i][1], -p[i][0] + 1), end=", ")