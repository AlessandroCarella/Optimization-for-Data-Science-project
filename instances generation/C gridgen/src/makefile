CC = gcc
CFLAGS = -O
LDFLAGS = -lm

OBJS = gridgen.o

gridgen: $(OBJS)
	$(CC) -o $@ $(OBJS) $(LDFLAGS)

gridgen.o: gridgen.c
