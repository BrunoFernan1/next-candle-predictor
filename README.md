📊 Metabase: Ferramenta de Business Intelligence (via Docker Compose)
===============================

![Release Date Badge](https://img.shields.io/badge/Release_date-2025,_nov-blue) ![Status Badge](https://img.shields.io/badge/Status-Piloto-orange)

<br>

# Tópicos

* [Descrição do Projeto](#-Descrição-do-projeto)
* [Tecnologias](#-:heavy_check_mark:-Tecnologias)
* [Arquitetura do Projeto](#-:triangular_ruler:-Arquitetura-do-Projeto)
* [Subindo o Ambiente via Docker Compose](#-:whale2:-Subindo-o-Ambiente-via-Docker-Compose)
* [Acessos aos Serviços (default)](#-:globe_with_meridians:-Acessos-aos-Serviços-(default))
* [Organização do Projeto](#-:file_folder:-Organização-do-Projeto)
* [Participantes do Projeto](#-:alien:-Participantes-do-Projeto)

<br>

# Descrição do Projeto
Este projeto provisiona um **ambiente de Visualização de Dados (BI) local** utilizando **Metabase** via Docker Compose. O objetivo é oferecer dashboards interativos, gráficos e relatórios a partir de diversas fontes de dados, como banco SQL, Datalakes e APIs.


#### Próximos passos incluem:

- Pilotar a estrutura localmente e coletar feedbacks.

- Desenvolver relatórios e dashboards a partir dos dados armazenados no Datalake (MinIO) utilizando o Trino + Hive como mecanismo de busca.

- Evolução contínua da documentação e escopo à medida que o projeto avança.

<br>

> **Nota**: Esta é uma documentação inicial e será expandida conforme a maturidade do projeto aumentar.

<br>

# :heavy_check_mark: Tecnologias

- Image Builded:
  - **Metabase:** `metabase/metabase:v0.56.9.3`
  - **PostgreSQL (Banco de dados da aplicação):** `postgres:16`


- Virtualização por Contêineres:
  - **Docker Compose**

<br>

Para mais informações, por favor consulte o arquivo `docker-compose.yaml`.

<br>

# :triangular_ruler: Arquitetura do Projeto
<img loading="lazy" src="doc/img/arquitetura_projeto.png" width=1400><br><sub>Proposta de Arquitetura para Pipeline de Dados: MinIO + Trino + Hive + Airflow + Metabase</sub>

### Descrição dos Serviços/Componentes:
- **MinIO:** Armazena dados em formato de objetos (compatível com S3).  
- **Hive Metastore:** Gerencia metadados das tabelas e schemas.  
- **Trino:** Engine distribuída para consultas SQL sobre dados no MinIO via Hive connector.
- **Apache Airflow:** Orquestra o pipeline de dados.
- **Metabase:** Cria dashboards interativos e relatórios analíticos.
- **Docker Compose:** Virtualiza os serviços/componentes em Contêineres Docker.<br>

> Para mais informações sobre os serviços MinIO, Trino e Hive Metastore, consulte o repositório em http://gitlab.comunikime.com/devsp/produtos-comunikime/data-intelligence/devops/datalake-minio-trino.

> Para mais informações sobre o orquestrador Apache Airflow, consulte o repositório em http://gitlab.comunikime.com/devsp/produtos-comunikime/data-intelligence/devops/apache-airflow.

<br>

# :whale2: Subindo o Ambiente via Docker Compose

### Pré-requisitos: 
Antes de prosseguir, certifique-se de que os componentes abaixo estejam instalados no seu ambiente:

  - **Docker:** 28.5.1 ou superior
    ```bash
    # verificar se já tem instalado
    docker --version
    ```

    <br>

  - **Docker Compose:** v2.40.1 ou superior
    ```bash
    # verificar se já tem instalado
    docker compose version
    ```

    <br>

  - **Git:** 2.43.0 ou superior
    ```bash
    # verificar se já tem instalado
    git --version
    ```

### 1) Clone o repositório:
```bash
git clone http://gitlab.comunikime.com/devsp/produtos-comunikime/data-intelligence/devops/metabase.git
```

### 2) Entre no diretório:
```bash
cd metabase
```

### 4) Suba o ambiente:
```bash
docker compose up -d
```

### 4.1) Para verificar os contêineres:
```bash
docker ps
```

### Caso queira encerrar os contêineres (atenção!):
```bash
docker compose down
```

<br>

# :globe_with_meridians: Acessos aos Serviços (default)

| Serviço | Porta | Usuário | Senha |
|------------|----------------|------------|------------|
| Metabase UI | 3000 | | |

> O usuário e senha são criados através da interface de usuário.

<br>

# :open_file_folder: Organização do Projeto
------------

    ├── README.md                        <- Saiba mais sobre o projeto, como instruções de uso e configuração.
    │
    ├── doc                                         
    │   └── img                          <- Imagens utilizadas no README.md, como participantes do projeto e arquitetura.
    │
    ├── volumes                                         
    │   └── metabase-data                <- Volume local montado no container do Metabase (em /metabase), para armazenar dados internos, plugins e etc.   
    │
    └── docker-compose.yaml              <- Arquivo de definição dos serviços Docker (Metabase, Postgres, etc)          

--------

<br>

# :alien: Participantes do Projeto
As pessoas abaixo contribuiram diretamente neste projeto.

| <img loading="lazy" src="doc/img/equipe-bruno-fernandes.jpeg" width=90><br><sub>Bruno Fernandess</sub> |  <img loading="lazy" src="doc/img/equipe-pedro-souza.jpg" width=90><br><sub>Pedro Souza</sub> |  
| :---: | :---: |
