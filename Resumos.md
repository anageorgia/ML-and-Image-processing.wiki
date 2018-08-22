Resumos de artigos estudados para o PIBIC 17-18

## 1. Computer-aided classification of lung nodules on computed tomography images via deep learning technique                    
O diagnóstico por computador (Computer-Aided Diagnosis - CAD) é um campo de pesquisa preocupado com a oferta de uma opinião quantitativa para melhorar o processo de diagnóstico clínico. Um esquema CAD tradicional geralmente envolve várias tarefas de processamento de imagem e, em seguida, executa uma tarefa de classificação para a diferenciação de um tumor (ou lesão).

O problema específico visado neste artigo é a diferenciação de um nódulo pulmonar em imagens de tomografia computadorizada. Os modelos de Deep Belief Network (DBN) e de Convolutional Neural Network (CNN) foram testados usando o conjunto de dados público do Lung Image Database Consortium para classificação de malignidade de nódulos pulmonares sem calcular as características de morfologia e textura. No experimento, todos os DBNs foram pré-treinados de forma não supervisionada usando RBMs. Os RBMs foram treinados usando descendência de gradiente estocástica. Dois métodos baseados em recursos (feature-based) foram implementados como linhas de base para ilustração da eficácia das técnicas de deep learning em relação ao problema de classificação do nódulo neste estudo.

Com base nos testes realizados, é mostrada uma tabela com os resultados de eficiência comparando as técnicas e pode-se observar que DBN e CNN superam os métodos feature-computing (SIFT e Fractal), confirmando a eficácia de técnicas de deep learning em relação ao problema CAD de classificação de nódulos pulmonares em imagens de tomografia computadorizada.


## 2. Boosting feature selection for Neural Network based regression
Em grande parte dos problemas de regressão não é fácil encontrar recursos relevantes a partir de um conjunto de potenciais variáveis de entrada. No caso de regressões baseadas em imagem, por exemplo, o número de pixels (que corresponde à dimensão de entrada) é muito grande e o nível destes pixels talvez não seja necessariamente adequado para um problema particular. Neste artigo os autores propõem um novo método combinando uma estratégia de aumento para a seleção de recursos e uma rede neural para a regressão, apresentando uma estrutura para aprender simultaneamente características relevantes e o regressor correspondente.

Foi apresentado um algoritmo de seleção de entrada impulsionado para regressão, o BISAR (Boosted Input Selection Algorithm for Regression), que combina um filtro e uma abordagem de wrapper. Sua estratégia visa diminuir a taxa de erro de um classificador/regressor focando-se em cada iteração em exemplos que são difíceis de classificar/regredir. Em cada iteração, o peso dos exemplos de treinamento depende do desempenho do classificador/regressor na iteração anterior. O Fuzzy Functional Criterion (FCC), novo filtro usado para selecionar recursos relevantes e uma nova estratégia de aumento que seleciona entradas complementares incrementalmente novas para o regressor são destacadas pelos autores como sendo as duas principais contribuições deste trabalho.

Uma comparação com a CNN (Redes Neurais Convolucionais) mostrou que o BISAR é muito melhor (Pointing Dataset) ou bastante equivalente (FacePix Dataset), o que o torna muito promissor, já que a rede neural convolucional é conhecida por serem regressores poderosos na comunidade de reconhecimento de padrões. Os resultados do BISAR foram avaliados e encontrados equivalentes a três métodos de última geração no banco de dados de apontar (Pointing Dataset). 


## 3. No-reference image quality assessment using Prewitt magnitude based on convolutional neural networks
A avaliação da qualidade de imagem (IQA - Image Quality Assessment) passou a ser imprescindível para a maioria das aplicações de processamento de imagens uma vez que há um certo processo de degradação nas imagens digitais. Existem dois tipos de IQA: subjetiva, onde a avaliação é feita por grupos de observadores humanos para marcar as imagens distorcidas (o que torna este método demorado e caro) e a objetiva, que se divide em três categorias, IAQ de referência (FR), IQA de referência reduzida (RR) e IQA sem referência (NR). Nos dois primeiros casos, é necessário imagens de referência (ideais) para comparar e calcular seus o níveis de degradação. No entanto, em muitas aplicações práticas, a informação de versões perfeitas de imagens distorcidas não está disponível, então NR-IQA é desejável.

Este trabalho apresenta um algoritmo melhorado da avaliação de qualidade de imagem sem referência. Uma rede análoga da CNN é aplicada para obter pontuações de qualidade referentes à imagem de entrada. Em seguida, a magnitude Prewitt de imagens segmentadas é introduzida para calcular o peso de manchas na imagem correspondente. Depois de ponderar as pontuações de qualidade de manchas de imagem para obter a média de pontuação de qualidade ponderada, o resultado final de qualidade calculado indica a qualidade das imagens. Por fim, um índice de qualidade final é calculado, o que significa a qualidade das imagens.

Os autores julgam este trabalho como inovador pelo fato da estrutura da CNN utilizada ter sido projetada por eles mesmos e também pelo fato de terem resolvido um problema tradicional de IQA através da aplicação de deep learning. Além disso, o módulo combina as vantagens do aprendizado profundo e do HVS (Human Visual System), que é sensível às bordas e contornos da imagem. Ao usar o algoritmo de segmentação para obter a imagem segmentada e usar o operador Prewitt na imagem segmentada, o módulo pode obter os valores ponderados em linha com o HVS, o que melhora a consistência da avaliação subjetiva e objetiva da qualidade da imagem. A conclusão é de que os resultados experimentais em vários tipos de distorção de imagem demonstram que o algoritmo proposto atinge um bom desempenho.


## 4. Segmentation of Bone Structure in X-ray Images using Convolutional Neural Network                  
O processo de segmentação de imagem consiste no primeiro passo necessário para qualquer método automático de extração de dados de uma imagem. No casos de imagens de raios-X, a segmentação é responsável por possibilitar a diferenciação o que é tecido ósseo do restante da imagem. São diversas as técnicas existentes atualmente, mas no geral elas precisam de intervenção humana no processo de segmentação. Este artigo sugere um novo método utilizando rede neural convolucional.

As redes neurais profundas estão entre os melhores modelos recomendados para este tipo de tarefas devido ao seu método de gerenciar para imitar o processo de reconhecimento humano no córtex visual. Seu modo de operação consiste em extrair algumas características para cada imagem e criar alguns mapas de recursos para cada nível de camada física da rede. o uso da CNN possibilita a inicialização aleatória de filtros cujos valores finais são determinados somente após o processo de treinamento da rede neural. Este procedimento apresenta uma dupla vantagem. Primeiro, os filtros são calibrados no conjunto de dados que devem ser reconhecidos e serão usados para treinar a rede. Em segundo lugar, a intervenção mínima do usuário (a rede pode calcular os parâmetros necessários).

Uma grande melhoria para as arquiteturas da CNN consistiu na introdução de camadas de agrupamento máximo (max-pooling). O papel principal desta camada é extrair apenas os melhores recursos existentes em um determinado período de tempo e eliminar os demais. Este método está altamente conectado à capacidade de generalização/especialização da rede. Desta forma, o uso da CNN torna o método dos autores totalmente automático quando comparado a outros métodos de segmentação de imagens de raios-X, abrindo perspectivas para sua aplicação em outras imagens médicas também.


## 5. A Hierarchical Oil Tank Detector With Deep Surrounding Features for High-Resolution Optical Satellite Imagery
O artigo propõe uma forma de detecção automática de tanques de petróleo em imagens de satélite. Tais tanques apresentam uma forma circular e muitas vezes são de difícil detecção nas imagens até para os humanos. Os alvos focados são selecionados a partir das áreas bem contrastadas onde os objetivos são geralmente mais brilhantes do que o plano de fundo. Essas aplicações, portanto, podem não ser práticas para o caso de imagens com baixo contraste. Para investigar este problema mais a fundo, o artigo utiliza abordagem (já anteriormente utilizada na detecção de aeronaves no aeroporto, navios no mar) de considerar os arredores do alvo. Para os tanques de óleo, a área ao redor do alvo pode incluir sombras, oleodutos e alguns outros tanques de óleo, e essa informação pode nos ajudar a distinguir alvos do fundo.

O método proposto dividido em três módulos: 1. seleção de candidatos; 2. extração de características; e 3. classificação. Primeiro, uma elipse modificada e um detector de segmento de linha (ELSD) com base na orientação do gradiente são usados para selecionar os candidatos na imagem. Esta fase de seleção é subdividida em duas: classificação e validação. Este processo de validação é adicionado ao ELSD tradicional e nomeado de ELSD Modificado. Através desta modificação foi possível diminuir a quantidade de alvos perdidos na imagem.

Posteriormente, o recurso que combina informações locais e circundantes em conjunto é extraído para representar a meta. O histograma de gradientes orientados (HOG) que pode capturar de forma confiável a informação da forma é extraído para caracterizar o patch local. Por ser aplicado localmente, é aqui nomeado local-HOG (LHOG).

Para a área circundante, a rede neural convolutiva (CNN) treinada no ImageNet Large Scale Visual Recognition Challenge 2012 (ILSVRC2012) é aplicada como um extrator de recursos da caixa preta para extrair as características (features) importantes ao redor. Então, a máquina vetorial de suporte linear (SVM) é utilizada como classificador para dar a saída final. O algoritmo de deep learning aplicado aqui é um modelo CNN existente treinado por Krizhevsky no concurso ILSVRC2012 devido a falta de dados rotulados na área estudada. Além disso, um método ELSD modificado é proposto para selecionar candidatos para melhorar a eficiência do sistema. Os resultados experimentais demonstram que o método proposto é robusto em diferentes origens complexas e possui alta taxa de detecção com poucos alarmes falsos.


## 6. Stacked Autoencoders for Unsupervised Feature Learning and Multiple Organ Detection in a Pilot Study Using 4D Patient Data                    
A análise de imagens médicas continua sendo uma das áreas menos estudadas de visão computacional. Para o treinamento de algoritmos de aprendizado de máquinas, as imagens médicas são mais difíceis de serem obtidas e os rótulos precisam de um conhecimento mais especializado para definir. Foram testadas a aplicação de métodos de deep learning para a identificação de órgãos em imagens médicas de ressonância magnética, com características hierárquicas visuais e temporais aprendidas para classificar classes de objetos a partir de um conjunto de dados DCE-MRI (imagem de ressonância magnética de contraste dinâmico) multimodal não rotulado para que apenas um treinamento fracamente supervisionado seja necessário para o classificador.

Um estudo 4D DCE-MRI é composto por conjuntos de dados em série 3D obtidos durante a administração de um contraste. O autores partem da hipótese de que, quando as características hierárquicas são aprendidas sem supervisão, representam características das classes de objetos que aparecem no conjunto de dados e, portanto, apenas uma "orientação aproximada" é necessária para treinar o classificador. Eles então comparam seu procedimento com a análise de componentes principais (PCA) e também comparam seu algoritmo com dois métodos de aprendizados estabelecidos para dados de imagens e séries temporais: histograma de gradientes orientados (HOG) e uma abordagem discreta à tranformação de Fourier (DFT). Mostram que um modelo de autoencoder (rede neural simétrica para aprender os recursos de um conjunto de dados de forma não supervisionada) esparso empilhado pode ser efetivamente usado para o aprendizado de recursos em um conjunto de dados complexos para o qual é difícil obter amostras rotuladas. Por fim, demonstram um método probabilístico baseado em partes para a detecção de objetos, que é usado para a localização de órgãos múltiplos, com os recursos multimodais aprendidos a partir de um conjunto de dados 4D DCE-MRI não rotulados.

Apesar de algumas limitações e dificuldades (dispor apenas de exames de pacientes com anomalias, pequena quantidade de amostras, análise de órgãos da região abdominal) os autores concluem que por não haver estudos prévios usando deep learning para detecção de órgãos heterogêneos em conjuntos de dados de imagens de ressonância magnética, os resultados deste estudo se mostram promissores.


## 7. Deep Learning with Hierarchical Convolutional Factor Analysis
Há um interesse recente em modelos de várias camadas, ou profundo, para a representação de dados gerais, especialmente no caso de imagens e sinais de áudio. Tais modelos são tradicionalmente implementados de forma hierárquica, primeiro aprendendo uma representação de dados em uma escala e usando esta saída como entrada para o próximo nível hierárquico. 

O artigo demonstra que a ideia de construir um modelo profundo não supervisionado pode ser lançada em termos de hierarquia de modelos de análise fatorial, com os scores de fatores da camada L servindo como entrada para a camada L + 1. A computação dos parâmetros do modelo dependentes da camada é implementada dentro de uma configuração bayesiana, empregando uma amostra de Gibbs e uma análise bayesiana variada (VB) que explora explicitamente a natureza convolucional da expansão. Para abordar dados em larga escala e transmissão, uma versão online do VB também é desenvolvida. O número de elementos de dicionário em cada camada é inferido a partir dos dados, com base em uma implementação beta-Bernoulli do processo de buffet indiano (IBP).

De maneira geral, eles concluem que a distribuição posterior no número de elementos de dicionário pode mudar em função do tipo de imagens consideradas. No entanto, com base na execução da estrutura IBP em uma determinada classe de imagens, pode-se configurar com segurança o número de elementos do dicionário no modo posterior.


## 8. Computer-Aided Diagnosis with Deep Learning Architecture - Applications to Breast Lesions in US Images and Pulmonary Nodules in CT Scans

O diagnóstico assistido por computador (CADx) é um procedimento informatizado para fornecer uma segunda opinião objetiva para a assistência de interpretação e diagnóstico de imagem médica. Uma das principais aplicações do CADx é na diferenciação de tumores/lesões malignas ou benignas. 

Para o problema do CADx, um modelo de rede neural convolucional específico, Overfeet, foi empregado no trabalho para classificar o tipo específico de nódulos peri-fissurais. Foi explorado ainda mais o modelo de deep learning do autoencoder de remoção de ruídos empilhado (SDAE) para a diferenciação de tipos distintos de lesões/nódulos retratados com diferentes modalidades de imagem. A arquitetura SAE/SDAE pode descobrir automaticamente os diversos padrões representativos dos dados com o mecanismo intrínseco de reconstrução de dados. Dois métodos de CADx (RANK e CURVE), que foram especificamente desenvolvidos para as aplicações de mama e pulmão, respectivamente, e características morfológicas clínicas (MORPH) foram implementados para comparação de desempenho.

Os resultados experimentais mostram que o CADx baseado em deep learning pode alcançar um melhor desempenho de diferenciação do que os métodos de comparação em diferentes modalidades e doenças.



***

# REFERÊNCIAS

HUA, Kai-Lung et al. Computer-aided classification of lung nodules on computed tomography images via deep learning technique. OncoTargets and therapy, v. 8, 2015.

BAILLY, Kevin; MILGRAM, Maurice. Boosting feature selection for neural network based regression. Neural Networks, v. 22, n. 5-6, p. 748-756, 2009.

LI, Jie et al. No-reference image quality assessment using Prewitt magnitude based on convolutional neural networks. Signal, Image and Video Processing, v. 10, n. 4, p. 609-616, 2016.

CERNAZANU-GLAVAN, Cosmin; HOLBAN, Stefan. Segmentation of bone structure in X-ray images using convolutional neural network. Adv. Electr. Comput. Eng, v. 13, n. 1, p. 87-94, 2013.

ZHANG, Lu; SHI, Zhenwei; WU, Jun. A hierarchical oil tank detector with deep surrounding features for high-resolution optical satellite imagery. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, v. 8, n. 10, p. 4895-4909, 2015.

SHIN, Hoo-Chang et al. Stacked autoencoders for unsupervised feature learning and multiple organ detection in a pilot study using 4D patient data. IEEE transactions on pattern analysis and machine intelligence, v. 35, n. 8, p. 1930-1943, 2013.

CHEN, Bo et al. Deep learning with hierarchical convolutional factor analysis. IEEE transactions on pattern analysis and machine intelligence, v. 35, n. 8, p. 1887-1901, 2013.

CHENG, Jie-Zhi et al. Computer-aided diagnosis with deep learning architecture: applications to breast lesions in US images and pulmonary nodules in CT scans. Scientific reports, v. 6, p. 24454, 2016.

