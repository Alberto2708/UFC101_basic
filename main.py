import pickle


def main():

    with open('dataset/ucf101_2d.pkl', 'rb') as f:
        data = pickle.load(f)

        print(type(data['annotations']))
        print(len(data['annotations']))



if __name__ == "__main__":
    main()
