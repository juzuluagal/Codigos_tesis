def grafic(x, y, name, title, label_x, label_y,
                 x_2=0, l=False, c='b',
                 y2=None, name2=None, c2='r'): 
    import matplotlib.pyplot as plt

    plt.figure(figsize=(18, 6))

    plt.plot(x, y, label=name, color=c)

    if y2 is not None and name2 is not None:
        plt.plot(x, y2, label=name2, color=c2)

    plt.title(title, fontsize=16)
    plt.xlabel(label_x, fontsize=12)
    plt.ylabel(label_y, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)

    if l:
        max_val = max(y)
        if y2 is not None:
            max_val = max(max_val, max(y2))
            
        plt.vlines(x_2, 0, max_val, color='gray', linestyle='-.')

    plt.legend()
    plt.tight_layout()
    plt.show()
    return 