
CFILES1= genio.c genrmf.c genmain.c

OBJS= $(CFILES1:%.c=%.o)

CC= cc

OUTFILE = genrmf

CFLAGS=-O

LIBS = -lm 

main: ${OBJS} 
	${CC} ${OBJS} ${CFLAGS} ${LDFLAGS} -o ${OUTFILE} ${LIBS}
