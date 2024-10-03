# qui una guida veloce per generare le istanze del problema
la cartella è stata scaricata da https://commalab.di.unipi.it/datasets/mcf/ (Linear Min-Cost Flow Problems --> GridGraph --> quello che leggi qui

per quanto riguarda wsl o lo si scarica dal Microsoft store (windows) + https://learn.microsoft.com/it-it/windows/wsl/install

mac invece è un sistema unix quindi i comandi dovrebbero runnare senza problemi ma non ne sono sicuro al 100% 

------------------------------------------------------------------------------------------------------

scaricato il file per generare Linear Min-Cost Flow Problems chiamato gridgraph (link nella pagina)

------------------------------------------------------------------------------------------------------

estratto il file usando wsl (simulazione linux su windows) e unzippato come indicato sul sito

------------------------------------------------------------------------------------------------------

chiesto a gpt che cosa fossero i file e:
prompt mio:
@param @src @batch this is a folder i downloaded to generate Linear Min-Cost Flow Problems
explain what the files in the src folder and the batch file does, check the files in the param folder too to have a full context

The provided code and files are part of a system designed to generate Linear Min-Cost Flow Problems using a program called `ggraph`. Here's a breakdown of the components in the `src` folder, the `batch` file, and the `param` folder:

### `src` Folder
ggraph.f:
	This is the main Fortran source file for the ggraph program. It implements a generator for a max-flow min-cost directed grid graph. The program reads parameters such as height (h), width (w), maximum capacity (MAXCAP), maximum cost (MAXCOST), and a random seed (SEED) from standard input. It constructs a grid graph with specified properties and outputs the graph in DIMACS min format, which is a standard format for representing graph problems.

readme:
	This file contains documentation about the ggraph program, including its purpose, author information, input specifications, and references to algorithms used. It provides a detailed explanation of how the program works and the expected input/output formats.

makefile:
	This file is used to compile the ggraph.f source code into an executable. It specifies the compiler (f77), compiler flags (-O for optimization), and the rules for building the executable from the object files. The makefile simplifies the build process by allowing users to compile the program with a single command.


### `batch` File
- The `batch` file is a script that automates the execution of the `ggraph` program for multiple parameter sets. It uses a loop to iterate over a range of parameter files (from `ggraph1.par` to `ggraph10.par`) located in the `param` folder. For each parameter file, it runs the `ggraph` program, redirecting the input from the parameter file and the output to a corresponding `.dmx` file. The `nice` command is used to run the process with a lower priority, which can be useful for managing system resources.


### `param` Folder
The `param` folder contains several parameter files (`ggraph1.par`, `ggraph2.par`, ..., `ggraph10.par`). Each of these files is expected to contain specific input values for the `ggraph` program, such as:
Height (h)
Width (w)
Maximum capacity (MAXCAP)
Maximum cost (MAXCOST)
Random seed (SEED)

These parameter files allow users to easily configure different scenarios for generating grid graphs without modifying the source code. Each file corresponds to a different set of parameters, enabling batch processing of multiple graph generation tasks.

In summary, the src folder contains the source code and documentation for the ggraph program, the batch file automates the execution of this program with various parameter sets, and the param folder holds the parameter files that define the characteristics of the graphs to be generated. This setup is designed to facilitate the generation of linear min-cost flow problems efficiently.

------------------------------------------------------------------------------------------------------

installato csh usando il comando  sudo apt-get install csh (in wsl) (potrebbe servire runnare sudo apt-get update prima (se non trova il package))

------------------------------------------------------------------------------------------------------

runnato il comando csh batch nella cartella di ggraph

------------------------------------------------------------------------------------------------------

perchè il comando csh batch funzioni c'è bisogno di:
installare make ( sudo apt install make)
installare fortran (       sudo apt install gfortran)

After installing gfortran, you should update your makefile to use gfortran instead of f77. Modify the makefile as follows:
   CC = gfortran <---------IMPORTANTE
   CFLAGS = -O

   OBJS = ggraph.o

   ggraph: $(OBJS)
       $(CC) -o $@ $(OBJS)

   ggraph.o: ggraph.f

entrare nella cartella src ("cd src" dalla cartella principale di ggraph)
runnare il comando "make" cosi che il programma venga compilato --> verrà creato il file ggraph dal file ggraph.f

modificare il file batch in questo modo (il file ggraph è stato creato nella cartella source, non in ./ quindi va modificato il path che prende in input
nice 

foreach i ( 1 2 3 4 5 6 7 8 9 10 )

src/ggraph < param/ggraph$i.par >& ggraph$i.dmx <---------------QUESTA è LA LINEA IMPORTANTE

end

------------------------------------------------------------------------------------------------------

Ora i file .dmx contengono le matrici per il problema



